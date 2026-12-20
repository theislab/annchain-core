"""Plans, checked as a whole and run in memory, and chains: plans linked by the paths they write and read."""

from __future__ import annotations

import os
import shutil
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml

from annchain_core._planner import Keep, PlanError, Returns, _exists, checked, checked_chain, keep_after
from annchain_core._run import call
from annchain_core._step import BoundStep, BoundStepJSON, Step, _path, _plain, bind
from annchain_core._types import InputPaths, OutputPath, type_of
from annchain_core.fields.utils import fields_not_provided, format_field

type Preflight = Callable[[Plan, Sequence[BoundStep]], None]


class PlanStep:
    """One step of a plan.

    Which step, the objects it takes (``inputs``: step input -> object name), what its new outputs are called
    (``outputs``, default their own names) and its parameters.
    """

    def __init__(
        self,
        step: str | Step,
        *,
        inputs: Mapping[str, str | Mapping[str, str]],
        outputs: Mapping[str, str] | None = None,
        params: Mapping[str, Any] | None = None,
    ):
        self.step, self.inputs, self.outputs, self.params = step, dict(inputs), dict(outputs or {}), dict(params or {})

    @property
    def name(self) -> str:
        return self.step if isinstance(self.step, str) else self.step.name

    def to_dict(self, where: Callable[[Path], str] = str, folder: str | Path | None = None) -> dict:
        """The step as plain data, every parameter named, defaults too.

        The file then runs the same once other defaults appear. Target paths, relative to ``folder``, are written by
        ``where``.
        """
        bound = bind(self.step, self.params, folder=folder)
        s = bound.step
        out: dict[str, Any] = {"step": self.name, "inputs": self.inputs}
        out |= {"outputs": self.outputs} if self.outputs else {}
        for p in s._params:
            if p.name in bound.overwrite_targets:
                out[p.name] = {"path": where(bound.targets[p.name]), "overwrite": True}
            elif p.name in bound.targets:
                out[p.name] = where(bound.targets[p.name])
            elif p.name in bound.field_paths:  # a field parameter as its tuple path; YAML cannot hold a field object
                out[p.name] = _plain(bound.field_paths[p.name])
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
        return cls(
            d.pop("step"),
            inputs=d.pop("inputs", {}),
            outputs=d.pop("outputs", None),
            params=d,
        )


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
    returns
        What :meth:`run` returns: object name -> its fields to keep (``None``: all fields), as the object is
        once the plan ends. Without it, :meth:`run` returns ``{}``.
    """

    def __init__(
        self,
        inputs: Mapping[str, Any],
        steps,
        *,
        folder: str | Path | None = None,
        returns: Mapping[str, list | tuple | None] | None = None,
    ) -> None:
        if returns is not None and (
            not isinstance(returns, Mapping)
            or not all(isinstance(k, str) and (v is None or isinstance(v, list | tuple)) for k, v in returns.items())
        ):
            raise ValueError(f"returns maps object names to lists of fields, or to null, not {returns!r}")
        self.returns = dict(returns or {})
        self.folder = Path.cwd() if folder is None else Path(folder).resolve()
        self.inputs = {
            k: type(v)(_path(p, folder) for p in v.paths) if isinstance(v, InputPaths) else v for k, v in inputs.items()
        }
        self.steps = [s if isinstance(s, PlanStep) else PlanStep.from_dict(s) for s in steps]

    @classmethod
    def from_dict(cls, d: Mapping, folder: str | Path | None = None) -> Plan:
        if extra := set(d) - {"inputs", "steps", "returns"}:
            raise ValueError(f"a plan has inputs, steps and returns, not {sorted(extra)}")
        inputs = {}
        for k, v in (d.get("inputs") or {}).items():  # a path or a list of them is an InputPaths
            paths = [v] if isinstance(v, str | Path) else v
            is_paths = isinstance(paths, list) and len(paths) > 0 and all(isinstance(p, str | Path) for p in paths)
            inputs[k] = InputPaths(_path(p, folder) for p in paths) if is_paths else v
        return cls(inputs, d["steps"], folder=folder, returns=d.get("returns"))

    @classmethod
    def load(cls, path: str | Path) -> Plan:
        """A plan from YAML; relative paths are relative to the file. A file of several plans is a :class:`Chain`."""
        if "plans" in (d := _read_yaml(path)):
            raise ValueError(f"{path} holds several plans; load it with annchain_core.Chain.load")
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
        out = {"inputs": inputs, "steps": [s.to_dict(where, self.folder) for s in self.steps]}
        return out | ({"returns": _plain(self.returns)} if self.returns else {})

    def to_yaml(self, path: str | Path) -> None:
        """Write the plan to ``path``, its paths relative to the file."""
        _write_yaml(path, self.to_dict(relative_to=Path(path).parent))

    def check(self, *, preflight: Preflight | None = None) -> list[BoundStepJSON]:
        """Check the whole plan from metadata and declarations, reading no data; :class:`PlanError` lists every problem.

        After these checks, an optional ``preflight(plan, steps)`` receives the plan and its
        :class:`BoundStep` objects in order. Treat both as read-only. Raise :class:`PlanError` to reject the plan.

        Returns what each step does, as :meth:`Step.bind` gives it.
        """
        return [b.to_json() for b in checked(self, preflight)[0]]

    def run(self, *, preflight: Preflight | None = None) -> dict[str, Any]:
        """Check, then run every step in memory, each write step writing its target.

        The optional ``preflight`` runs as in :meth:`check`, before any step or target changes.

        Return a dict of the requested objects in order, or ``{}`` without ``returns``. Use ``None`` to keep
        all fields. Writes stay local to this run. Selections are private containers.
        Their elements are borrowed. Results can share storage.
        """
        return self._run(*checked(self, preflight))

    def _run(self, bound_steps: list[BoundStep], returns: Returns) -> dict[str, Any]:
        initial, keep = keep_after(self, bound_steps, returns)
        state = dict(self.inputs)
        borrowed = {id(value) for value in self.inputs.values()}
        _retain(state, initial, returns, borrowed)
        for s, bound, after in zip(self.steps, bound_steps, keep, strict=True):
            on_disk = {k: p for k, p in bound.targets.items() if _exists(p)}
            if existing := [str(p) for k, p in on_disk.items() if k not in bound.overwrite_targets]:
                raise FileExistsError(f"{bound.name}: {existing[0]} exists; targets are written once")
            for p in on_disk.values():
                if p.is_dir() and not p.is_symlink():
                    shutil.rmtree(p)
                else:
                    p.unlink()
            for p in bound.targets.values():
                p.parent.mkdir(parents=True, exist_ok=True)
            values = {
                inp: {k: state[v] for k, v in b.items()} if isinstance(b := s.inputs[inp], Mapping) else state[b]
                for inp in bound.step.inputs
            }
            targets = {k: OutputPath(p) for k, p in bound.targets.items()}
            state.update({s.outputs.get(o, o): v for o, v in call(bound, values, targets).items()})
            del values
            if missing := [str(p) for p in bound.targets.values() if not _exists(p)]:
                raise ValueError(f"{bound.name}: nothing was written to {missing}")
            _retain(state, after, returns, borrowed)
        # Read-only caller inputs need a separate container only if returned.
        for name, fields in returns.items():
            value = state[name]
            if id(value) in borrowed and not isinstance(value, InputPaths):
                state[name] = type_of(type(value)).select(value, fields, project=True)
        return {name: state[name] for name in returns}


def _retain(state: dict[str, Any], keep: Keep, returns: Returns, borrowed: set[int]) -> None:
    """Drop finished fields and isolate caller containers before writes, even under a new output name."""
    for name, future in keep.items():
        if future is None:
            del state[name]
            continue
        reads, writes = future
        value = state[name]
        t = type_of(type(value))
        handler = t.handler
        if handler is None or isinstance(value, InputPaths):
            continue
        caller_input = id(value) in borrowed
        wanted = returns.get(name)
        # Check the return as soon as it is final, even before a later whole-object read.
        have = tuple(handler.fields(value)) if wanted and not writes else None
        if have is not None and wanted and (missing := fields_not_provided(wanted, have)):
            raise ValueError(f"returns {list(map(format_field, missing))} of {name!r}, which it does not hold")
        if caller_input and not writes:
            continue
        if () in reads:
            if caller_input:
                state[name] = t.select(value, None, project=True)
            continue
        if have is None:
            have = tuple(handler.fields(value))
        # Preserve both sides of a possible overwrite until the writer checks it.
        prefixes = reads | writes
        parents = {w[:i] for w in writes for i in range(1, len(w))}
        fields = [f for f in have if f in parents or any(f[:i] in prefixes for i in range(1, len(f) + 1))]
        if caller_input or len(fields) < len(have):
            state[name] = t.select(value, fields, project=True)


def _read_yaml(path: str | Path) -> dict:
    if not isinstance(d := yaml.safe_load(Path(path).read_text()), dict):
        raise ValueError(f"{path} holds no plan")
    return d


def _write_yaml(path: str | Path, d: dict) -> None:
    Path(path).write_text(yaml.safe_dump(d, sort_keys=False))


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
        """``plans: {name: {inputs, steps, returns}}``, or one plan (named ``main``); paths relative to the file."""
        d = _read_yaml(path)
        folder = Path(path).parent
        if "plans" not in d:
            return cls({"main": Plan.from_dict(d, folder)})
        if extra := set(d) - {"plans"}:
            raise ValueError(f"a chain of several plans has only 'plans', not {sorted(extra)}")
        return cls({k: Plan.from_dict(p, folder) for k, p in d["plans"].items()})

    def to_yaml(self, path: str | Path) -> None:
        _write_yaml(path, {"plans": {k: p.to_dict(relative_to=Path(path).parent) for k, p in self.plans.items()}})

    def _checked(self, only: str | None, preflight: Preflight | None) -> dict[str, list[BoundStep]]:
        if only is not None and only not in self.plans:
            raise PlanError(f"no plan {only!r}; the plans are {list(self.plans)}")
        plans = self.plans if only is None else {only: self.plans[only]}
        return checked_chain(plans, preflight)

    def check(self, only: str | None = None, *, preflight: Preflight | None = None) -> dict[str, list[BoundStepJSON]]:
        """Check every plan before anything runs; :class:`PlanError` lists every problem.

        A plan's inputs are checked against what earlier plans write. With ``only``, that plan alone, whose inputs
        must exist. After the chain passes, call ``preflight`` as in :meth:`Plan.check` once per selected plan.
        Returns, for each plan checked, what each step does, as :meth:`Step.bind` gives it.
        """
        return {name: [b.to_json() for b in bs] for name, bs in self._checked(only, preflight).items()}

    def run(self, only: str | None = None, *, preflight: Preflight | None = None) -> list[str]:
        """Check the selected plans, including any preflight, before running the first. Return the names run."""
        plans = self._checked(only, preflight)
        for name, steps in plans.items():
            # Recheck the files earlier plans wrote without resolving targets or binding parameters again.
            plan = self.plans[name]
            plan._run(*checked(plan, bindings=steps))
        return list(plans)
