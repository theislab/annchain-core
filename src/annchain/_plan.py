"""Plans and chains.

A :class:`Plan` is steps over named objects, checked as a whole before anything runs, then run in memory in one process.
Data enters through steps that read paths (loads) and leaves through steps that write :class:`OutputPath` paths; targets
are published together once every step has run. A :class:`Chain` is plans in order, linked by paths: a later plan reads
what an earlier one writes, so each plan can be its own process.
"""

from __future__ import annotations

import os
import shutil
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import ExitStack, contextmanager, suppress
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from types import UnionType
from typing import Any

import yaml

from annchain._run import call, fields_of, forms_by_field, input_problems
from annchain._step import BoundStep, Step, _path, _plain, bind
from annchain._types import InputPaths, OutputPath, RegisteredType, coerce_paths, forms_of, is_paths, type_of
from annchain.fields import ALL_FIELDS, Field, same_fields_as
from annchain.fields.utils import field_is_under, field_is_under_any, fields_under


@dataclass(frozen=True)
class Known:
    """What the planner knows of an object's fields.

    ``fields`` are those listed, with their possible forms (``None``: unknown); ``unlisted`` are prefixes whose fields
    are not known until the plan runs, such as what a write takes of an object seen only once it is read. ``{()}``: no
    field is known.
    """

    fields: dict[Field, tuple[str, ...] | None]
    unlisted: frozenset[Field] = frozenset()

    def taken(self, reads: Iterable[Field]) -> Known:
        """What ``reads`` take of the object."""
        reads = list(reads)
        unlisted = {r for r in reads if field_is_under_any(r, self.unlisted)}
        return Known(
            fields_under(self.fields, reads),
            frozenset(unlisted | {u for u in self.unlisted if field_is_under_any(u, reads)}),
        )


UNKNOWN = Known({}, frozenset({ALL_FIELDS}))


class PlanError(ValueError):
    """Every problem the planner found, one per line."""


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


@dataclass
class _Obj:
    type: RegisteredType
    known: Known
    ref: InputPaths | None = None
    value: Any = None
    """An in-memory input, typed by what reads it: a list may be a ``list[ad.AnnData]``."""


def _in_memory(t: RegisteredType, value: Any) -> _Obj:
    return _Obj(t, Known(forms_by_field(fields_of(t, value))), value=value)


def _forms(fields: Iterable[Field], produced: Mapping[Field, tuple[str, ...]]) -> dict[Field, tuple[str, ...] | None]:
    """Each field with the forms produced for its longest prefix; ``None`` for none."""
    deepest = sorted(produced.items(), key=lambda kv: -len(kv[0]))
    return {f: next((ids for sel, ids in deepest if field_is_under(f, sel)), None) for f in fields}


def _may_be(cls: Any, annotation: Any) -> bool:
    """Whether a value of ``cls`` (a class or a union) may be an ``annotation``; the step checks it when it runs."""
    members = cls.__args__ if isinstance(cls, UnionType) else (cls,)
    return cls == annotation or (
        isinstance(annotation, type) and any(isinstance(c, type) and issubclass(c, annotation) for c in members)
    )


def _taken(path: Path) -> bool:
    return path.exists() or path.is_symlink()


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
        bound_steps, errors, _ = self._simulate({})
        if errors:
            raise PlanError("\n".join(errors))
        return bound_steps

    def _simulate(self, pending: Mapping[Path, Known]) -> tuple[list[BoundStep], list[str], dict[Path, Known]]:
        """Walk the plan on what is known of its inputs.

        ``pending`` are paths earlier plans will write, with their fields. Returns the bound steps, every problem, and
        the paths this plan writes.
        """
        errors: list[str] = []
        objs: dict[str, _Obj] = {}
        for name, src in self.inputs.items():
            if isinstance(src, InputPaths):
                if missing := [str(p) for p in src.paths if not p.exists() and p not in pending]:
                    errors.append(f"input {name!r}: {missing} do not exist, and no earlier plan writes them")
                objs[name] = _Obj(type_of(type(src)), UNKNOWN, src)
            else:
                objs[name] = _in_memory(type_of(type(src)), src)
        written: dict[Path, Known] = {}
        bound_steps = []
        for i, s in enumerate(self.steps, 1):
            try:
                bound = bind(s.step, s.params, s.impl, folder=self.folder)
            except Exception as e:  # noqa: BLE001  # a check hook may raise anything: report it with the rest
                errors.append(f"step {i} ({s.name}): {e}")
                continue
            bound_steps.append(bound)
            errors += [f"step {i} ({bound.label}): {e}" for e in _check_step(s, bound, objs, pending, written)]
        return bound_steps, errors, written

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


def _check_step(s: PlanStep, bound: BoundStep, objs: dict[str, _Obj], pending, written) -> list[str]:
    st, errors = bound.step, []
    if extra := set(s.inputs) - set(st.inputs):
        errors.append(f"has no inputs {sorted(extra)}; its inputs are {list(st.inputs)}")
    if extra := set(s.outputs) - set(bound.outputs):
        errors.append(f"has no new outputs {sorted(extra)}; they are {list(bound.outputs)}")
    names = [s.inputs[i] for i in st.inputs if i in s.inputs]
    if len(set(names)) != len(names):
        errors.append("binds one object to two of its inputs")
    outs = [s.outputs.get(o, o) for o in bound.outputs]
    if len(set(outs)) != len(outs):
        errors.append("binds two outputs to one object")
    if clash := sorted(set(outs) & set(objs)):
        errors.append(f"new objects {clash} would reuse names in use")
    given: dict[str, _Obj] = {}
    forms: dict[str, dict[Field, Any]] = {}  # of a path input, how its files hold each field
    stored: dict[str, dict[Field, Any]] = {}
    for inp, annotation in st.inputs.items():
        name = s.inputs.get(inp)
        if name is None:
            errors.append(f"input {inp!r} is not bound to an object")
            continue
        if name not in objs:
            errors.append(f"input {inp!r}: no object {name!r} (have {sorted(objs)})")
            continue
        obj, want = objs[name], type_of(annotation)
        if obj.ref is not None and want.holds(ref := coerce_paths(want, obj.ref)):
            try:
                known, stored[inp] = _listed(want, ref, bound.reads[inp], pending)
                obj = _Obj(want, known, ref)
            except Exception as e:  # noqa: BLE001  # the type's handler may raise anything: report it with the rest
                errors.append(f"input {inp!r}: {name!r}: {e}")
                continue
        elif obj.value is not None and obj.type.handler is None and want.holds(obj.value):  # a list as list[Bag]
            obj = objs[name] = _in_memory(want, obj.value)
        if not (want.holds(obj.value) if obj.value is not None else _may_be(obj.type.cls, annotation)):
            hint = (
                "; read it with a load step"
                if obj.ref is not None
                else "; give a path as InputPaths(...)"
                if is_paths(want.cls)
                else ""
            )
            errors.append(f"input {inp!r}: {name!r} is of type {obj.type.name}; the step takes {want.name}{hint}")
            continue
        given[inp] = obj
        if want.handler is None and obj.type.handler is not None:  # a fielded value taken whole
            seen = {ALL_FIELDS: forms_of(obj.value) if obj.value is not None else None}
        else:
            seen = dict(obj.known.fields)
        errors += input_problems(bound, inp, name, seen, obj.known.unlisted if want.handler is not None else ())
        forms[inp] = seen | stored.get(inp, {})
    if len(forms) == len(st.inputs):
        try:
            bound = bound.with_input_forms(forms)
        except Exception as e:  # noqa: BLE001  # the implementation's own code: report it with the rest
            errors.append(str(e))
    for o, (cls, fields) in bound.outputs.items():
        t, produced = type_of(cls), bound.produces.get(o, {})
        if t.handler is None:
            have = Known(_forms([ALL_FIELDS], produced))
        elif isinstance(fields, same_fields_as):
            if fields.name in given:
                taken = given[fields.name].known.taken(bound.reads[fields.name])
                have = Known(_forms(taken.fields, produced), taken.unlisted)
            else:
                have = UNKNOWN
        else:  # [ALL_FIELDS]: fields known once the step runs
            listed = [f for f in fields if f != ALL_FIELDS]
            have = Known(
                _forms(listed, produced), frozenset({ALL_FIELDS}) if len(listed) < len(fields) else frozenset()
            )
        objs[s.outputs.get(o, o)] = _Obj(t, have)
    for inp, ws in bound.writes.items():
        if inp in given:
            old = given[inp].known
            given[inp].known = Known(old.fields | _forms(ws, bound.produces.get(inp, {})), old.unlisted)

    for k, path in bound.targets.items():
        if _taken(path):
            errors.append(f"{k}: {path} exists; targets are written once")
        elif path in pending or path in written:
            errors.append(f"{k}: {path} is written twice")
        elif nested := [p for p in (*pending, *written) if path.is_relative_to(p) or p.is_relative_to(path)]:
            errors.append(f"{k}: {path} and {nested[0]}, also written, are nested")
        elif inside := [n for n, o in objs.items() if o.ref and any(path.is_relative_to(p) for p in o.ref.paths)]:
            errors.append(f"{k}: {path} is inside input {inside[0]!r}; a plan does not write to its inputs")
        read = [obj.known.taken(bound.reads[i]) for i, obj in given.items() if type_of(st.inputs[i]).handler]
        fields = {f: None for r in read for f in r.fields}  # forms on disk are the load's to say
        unlisted = frozenset().union(*(r.unlisted for r in read))
        written[path] = Known(fields, unlisted) if fields or unlisted else UNKNOWN
    return errors


def _listed(
    t: RegisteredType, ref: InputPaths, reads: tuple[Field, ...], pending: Mapping[Path, Known]
) -> tuple[Known, dict[Field, Any]]:
    """The fields of files of type ``t``: of those that exist from its handler, of the rest from the plans writing them.

    Also how the files that exist hold each field: the handler's elements. Files have no forms. The handler also
    selects ``reads`` of them, which reads no data, so it refuses a read they cannot give before anything runs.
    """
    if t.handler is None:
        return Known({ALL_FIELDS: None}), {}
    existing = tuple(p for p in ref.paths if p.exists())
    out, elements = Known({}), {}
    if existing:
        t.handler.select(files := t.cls(existing), reads)
        elements = t.handler.fields(files)
        out = Known(dict.fromkeys(elements))
    for k in (pending.get(p, UNKNOWN) for p in ref.paths if p not in existing):  # a missing path is reported already
        out = Known(out.fields | k.fields, out.unlisted | k.unlisted)
    return out, elements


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
            bound_steps, problems, written = plan._simulate(pending)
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
