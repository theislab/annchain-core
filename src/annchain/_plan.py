"""Plans and chains.

A :class:`Plan` is steps over named objects, checked as a whole before anything runs, then run in memory in one process.
Data enters through steps that read paths (loads) and leaves through steps that write :class:`OutputPath` paths; targets
are published together once every step has run. A :class:`Chain` is plans in order, linked by paths: a later plan reads
what an earlier one writes, so each plan can be its own process.
"""

from __future__ import annotations

import os
import shutil
from collections.abc import Callable, Iterator, Mapping
from contextlib import ExitStack, contextmanager, suppress
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import yaml

from annchain._planner import Known, PlanError, _taken, simulate
from annchain._run import call
from annchain._step import BoundStep, Step, _path, _plain, bind
from annchain._types import InputPaths, OutputPath


class PlanStep:
    """One step of a plan.

    Which step, the objects it takes (``inputs``: step input -> object name), what its new outputs are called
    (``outputs``, default their own names), its implementation and its parameters.
    """

    def __init__(
        self,
        step: str | Step,
        *,
        inputs: Mapping[str, str],
        outputs: Mapping[str, str] | None = None,
        impl: str | None = None,
        **params,
    ):
        self.step, self.inputs, self.outputs, self.impl, self.params = (
            step,
            dict(inputs),
            dict(outputs or {}),
            impl,
            params,
        )

    @property
    def name(self) -> str:
        return self.step if isinstance(self.step, str) else self.step.name

    def to_dict(self, where: Callable[[Path], str] = str, folder: str | Path | None = None) -> dict:
        """The step as plain data, its implementation and every parameter named, defaults too.

        The file then runs the same once other implementations or defaults appear. Target paths, relative to
        ``folder``, are written by ``where``.
        """
        bound = bind(self.step, self.params, self.impl, folder=folder)
        s = bound.step
        for what, fn in (("step", s.fn), ("implementation", bound.impl.fn)):
            if fn.__module__ == "__main__":
                raise ValueError(
                    f"{what} {bound.label!r} is defined in __main__; a plan using it cannot rerun elsewhere"
                )
        out: dict[str, Any] = {"step": self.name, "inputs": self.inputs}
        out |= {"outputs": self.outputs} if self.outputs else {}
        out["impl"] = bound.impl.name
        for p in s._params:
            if p.name in bound.targets:
                out[p.name] = where(bound.targets[p.name])
            elif p.name in self.params:
                out[p.name] = _plain(self.params[p.name])
            else:
                try:
                    out[p.name] = _plain(p.default)
                except ValueError:
                    raise ValueError(f"{s.name}: the default of {p.name}, {p.default!r}, cannot be written") from None
        return out

    @classmethod
    def from_dict(cls, d: Mapping) -> PlanStep:
        d = dict(d)
        return cls(d.pop("step"), inputs=d.pop("inputs", {}), outputs=d.pop("outputs", None), **d)


def _source(v: Any, folder: str | Path | None = None) -> Any:
    """A plan input from YAML or the command line: a path or a list of them is a :class:`InputPaths`."""
    if isinstance(v, str | Path) or (isinstance(v, list) and v and all(isinstance(p, str | Path) for p in v)):
        return InputPaths(_path(p, folder) for p in (v if isinstance(v, list) else [v]))
    return v


class Plan:
    """Steps over named objects, run in memory in one process.

    Parameters
    ----------
    inputs
        Object name -> a value, or :class:`InputPaths` for a step that reads files. In a plan's dict, as in YAML,
        a path or a list of paths is an :class:`InputPaths`.
    steps
        :class:`PlanStep` objects, or their dicts as in ``chain.yml``.
    folder
        What relative paths, of inputs and targets, are relative to; by default the working directory when the plan
        is made.
    """

    def __init__(self, inputs: Mapping[str, Any], steps, *, folder: str | Path | None = None) -> None:
        self.folder = Path.cwd() if folder is None else Path(folder).resolve()
        self.inputs = {
            k: type(v)(_path(p, folder) for p in v.paths) if isinstance(v, InputPaths) else v for k, v in inputs.items()
        }
        self.steps = [s if isinstance(s, PlanStep) else PlanStep.from_dict(s) for s in steps]

    @classmethod
    def from_dict(cls, d: Mapping, folder: str | Path | None = None) -> Plan:
        if extra := set(d) - {"inputs", "steps"}:
            raise ValueError(f"a plan has inputs and steps, not {sorted(extra)}")
        inputs = {k: _source(v, folder) for k, v in (d.get("inputs") or {}).items()}
        return cls(inputs, d["steps"], folder=folder)

    @classmethod
    def load(cls, path: str | Path) -> Plan:
        """A plan from YAML; relative paths are relative to the file. A file of several plans is a :class:`Chain`."""
        if "plans" in (d := _read_yaml(path)):
            raise ValueError(f"{path} holds several plans; load it with annchain.Chain.load")
        return cls.from_dict(d, Path(path).parent)

    def to_dict(self, relative_to: str | Path | None = None) -> dict:
        """The plan as plain data; paths absolute, or relative to ``relative_to``."""

        def where(p: Path) -> str:
            return str(p) if relative_to is None else os.path.relpath(p, Path(relative_to).resolve())

        inputs = {}
        for k, v in self.inputs.items():
            if not isinstance(v, InputPaths):
                raise ValueError(f"input {k!r} is an in-memory {type(v).__name__}; write it to a path first")
            inputs[k] = where(v.paths[0]) if len(v.paths) == 1 else [where(p) for p in v.paths]
        return {"inputs": inputs, "steps": [s.to_dict(where, self.folder) for s in self.steps]}

    def to_yaml(self, path: str | Path) -> None:
        """Write the plan to ``path``, its paths relative to the file."""
        _write_yaml(path, self.to_dict(relative_to=Path(path).parent))

    def check(self) -> None:
        """Check the whole plan from metadata and declarations, reading no data; :class:`PlanError` lists every problem."""
        self._check()

    def _check(self) -> list[BoundStep]:
        bound_steps, errors, _ = simulate(self, {})
        if errors:
            raise PlanError("\n".join(errors))
        return bound_steps

    def run(self) -> dict[str, Any]:
        """Check, then run every step in memory and publish the targets.

        Returns the new outputs of the last step. Every other object is dropped after the last step that reads it, so
        what nothing else holds is freed as the plan runs. In-memory inputs get
        the fields steps add, as a step called directly adds them; pass copies to keep the originals.
        """
        bound_steps = self._check()
        last = {name: i for i, s in enumerate(self.steps) for name in s.inputs.values()}
        state, new = dict(self.inputs), {}
        with _staging() as stage:
            for i, (s, bound) in enumerate(zip(self.steps, bound_steps, strict=True)):
                targets = {k: OutputPath(stage(p)) for k, p in bound.targets.items()}
                values = {inp: state[s.inputs[inp]] for inp in bound.step.inputs}
                new = {s.outputs.get(o, o): v for o, v in call(bound, values, targets).items()}
                state.update(new)
                del values
                for name in [n for n in state if last.get(n, -1) <= i]:
                    del state[name]
        return new


def _read_yaml(path: str | Path) -> dict:
    if not isinstance(d := yaml.safe_load(Path(path).read_text()), dict):
        raise ValueError(f"{path} holds no plan")
    return d


def _write_yaml(path: str | Path, d: dict) -> None:
    Path(path).write_text(yaml.safe_dump(d, sort_keys=False))


@contextmanager
def _staging() -> Iterator[Callable[[Path], Path]]:
    """Stage targets next to their paths; publish them all when the block succeeds, else leave nothing."""
    staged: dict[Path, Path] = {}
    made: list[Path] = []  # folders made for targets
    try:
        with ExitStack() as stack:

            def stage(path: Path) -> Path:
                made.extend(p for p in path.parents if not p.exists())
                path.parent.mkdir(parents=True, exist_ok=True)
                folder = stack.enter_context(TemporaryDirectory(prefix=f".{path.name}.partial-", dir=path.parent))
                staged[path] = Path(folder) / path.name
                return staged[path]

            yield stage
            _publish(staged)
    except BaseException:
        for p in sorted(made, key=lambda p: -len(p.parts)):
            with suppress(OSError):  # not empty: someone else wrote there
                p.rmdir()
        raise


def _publish(staged: Mapping[Path, Path]) -> None:
    for final, tmp in staged.items():
        if tmp.is_symlink() or not (tmp.is_file() or tmp.is_dir()):
            raise ValueError(f"nothing was written to {final}")
        if _taken(final):
            raise FileExistsError(f"{final} exists")
    published: list[Path] = []
    try:  # link and mkdir fail on an existing path: a concurrent writer's result is never replaced
        for final, tmp in staged.items():
            if tmp.is_file():
                os.link(tmp, final)
                published.append(final)
            else:
                os.mkdir(final)
                published.append(final)
                tmp.rename(final)
    except BaseException:
        for p in published:
            shutil.rmtree(p, ignore_errors=True) if p.is_dir() else p.unlink(missing_ok=True)
        raise


class Chain:
    """Plans in order, linked by paths: a plan reads what an earlier one's targets will hold.

    Parameters
    ----------
    plans
        Plan name -> :class:`Plan` or its dict, in the order they run.
    """

    def __init__(self, plans: Mapping[str, Plan | Mapping]) -> None:
        self.plans = {k: p if isinstance(p, Plan) else Plan.from_dict(p) for k, p in plans.items()}

    @classmethod
    def load(cls, path: str | Path) -> Chain:
        """``plans: {name: {inputs, steps}, ...}``, or one plan (named ``main``); paths relative to the file."""
        d = _read_yaml(path)
        folder = Path(path).parent
        if "plans" not in d:
            return cls({"main": Plan.from_dict(d, folder)})
        if extra := set(d) - {"plans"}:
            raise ValueError(f"a chain of several plans has only 'plans', not {sorted(extra)}")
        return cls({k: Plan.from_dict(p, folder) for k, p in d["plans"].items()})

    def to_yaml(self, path: str | Path) -> None:
        _write_yaml(path, {"plans": {k: p.to_dict(relative_to=Path(path).parent) for k, p in self.plans.items()}})

    def check(self, only: str | None = None) -> None:
        """Check every plan before anything runs; :class:`PlanError` lists every problem.

        A plan's inputs are checked against what earlier plans write. With ``only``, that plan alone, whose inputs
        must exist.
        """
        self._check(only)

    def _check(self, only: str | None = None) -> dict[str, list[BoundStep]]:
        if only is not None:
            if only not in self.plans:
                raise PlanError(f"no plan {only!r}; the plans are {list(self.plans)}")
            return {only: self.plans[only]._check()}
        errors: list[str] = []
        out: dict[str, list[BoundStep]] = {}
        pending: dict[Path, Known] = {}
        for name, plan in self.plans.items():
            bound_steps, problems, written = simulate(plan, pending)
            errors += [f"plan {name!r}: {e}" for e in problems]
            pending |= written
            out[name] = bound_steps
        if errors:
            raise PlanError("\n".join(errors))
        return out

    def run(self, only: str | None = None) -> list[str]:
        """Check the chain (or only plan ``only``), then run each plan in order; returns the plans that ran."""
        self.check(only)
        ran = [name for name in self.plans if only in (None, name)]
        for name in ran:
            self.plans[name].run()
        return ran
