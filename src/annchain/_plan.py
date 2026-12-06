"""Plans and chains.

A :class:`Plan` is steps over named objects, checked as a whole before anything runs, then run in memory in one
process. Data enters through steps that read paths (loads) and leaves through steps that write :class:`Target` paths;
targets are published together once every step has run. A :class:`Chain` is plans in order, linked by paths: a later
plan reads what an earlier one writes, so each plan can be its own process.
"""

from __future__ import annotations

import os
import shutil
from collections.abc import Callable, Iterator, Mapping
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from types import UnionType
from typing import Any

import yaml

from annchain._run import call
from annchain._step import Declaration, Step, _plain, declare, get_step, same_as
from annchain.types import ALL, ANY, Field, PathReference, Target, Type, forms_of, show, type_of, within

Fields = dict[Field, tuple[str, ...]]
"""What the planner knows of an object: its fields and their possible forms (``()``: unknown)."""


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
        """The step as plain data; target paths, relative to ``folder``, are written by ``where``."""
        s = get_step(self.step)
        if s.fn.__module__ == "__main__":
            raise ValueError(f"step {self.name!r} is defined in __main__; a plan using it cannot rerun elsewhere")
        params = declare(s, self.params, self.impl, folder=folder).params
        out: dict[str, Any] = {"step": self.name, "inputs": self.inputs}
        out |= {"outputs": self.outputs} if self.outputs else {}
        out |= {"impl": self.impl} if self.impl is not None else {}
        return out | {k: where(params[k]) if k in s.targets else _plain(params[k]) for k in self.params}

    @classmethod
    def from_dict(cls, d: Mapping) -> PlanStep:
        d = dict(d)
        return cls(d.pop("step"), inputs=d.pop("inputs", {}), outputs=d.pop("outputs", None), **d)


def _source(v: Any, folder: str | Path | None = None) -> Any:
    """A plan input: a path or a list of them is a :class:`PathReference`, anything else a value."""
    if isinstance(v, str | Path) or (isinstance(v, list) and v and all(isinstance(p, str | Path) for p in v)):
        rel = lambda p: (Path(p) if folder is None or Path(p).is_absolute() else Path(folder) / p).resolve()
        return PathReference(map(rel, v if isinstance(v, list) else [v]))
    return v


@dataclass
class _Obj:
    type: Type
    fields: Fields
    ref: PathReference | None = None
    value: Any = None
    """An in-memory input, typed by what reads it: a list may be a ``list[ad.AnnData]``."""


def _in_memory(t: Type, value: Any) -> _Obj:
    fields = t.fields.fields(value) if t.fields is not None else {ALL: value}
    return _Obj(t, {f: forms_of(el) for f, el in fields.items()}, value=value)


def _has(fields: Fields, f: Field) -> bool:
    """Whether ``f`` is among ``fields``, or may be: ``ALL`` among them means the fields are unknown."""
    return f == ALL or ALL in fields or any(within(h, f) for h in fields)


def _forms(f: Field, produced: Mapping[Field, tuple[str, ...]]) -> tuple[str, ...]:
    forms = next((ids for sel, ids in sorted(produced.items(), key=lambda kv: -len(kv[0])) if within(f, sel)), ())
    return () if ANY in forms else forms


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
        Object name -> a path or a list of paths (a :class:`PathReference`, for a step that reads paths), or a value.
    steps
        :class:`PlanStep` objects, or their dicts as in ``chain.yml``.
    folder
        What relative paths, of inputs and targets, are relative to.
    """

    def __init__(self, inputs: Mapping[str, Any], steps, *, folder: str | Path | None = None) -> None:
        self.folder = folder
        self.inputs = {k: _source(v, folder) for k, v in inputs.items()}
        self.steps = [s if isinstance(s, PlanStep) else PlanStep.from_dict(s) for s in steps]

    @classmethod
    def from_dict(cls, d: Mapping, folder: str | Path | None = None) -> Plan:
        if extra := set(d) - {"inputs", "steps"}:
            raise ValueError(f"a plan has inputs and steps, not {sorted(extra)}")
        return cls(d.get("inputs") or {}, d["steps"], folder=folder)

    @classmethod
    def load(cls, path: str | Path) -> Plan:
        """A plan from YAML; relative paths are relative to the file. A file of several plans is a :class:`Chain`."""
        d = yaml.safe_load(Path(path).read_text())
        if "plans" in d:
            raise ValueError(f"{path} holds several plans; load it with annchain.Chain.load")
        return cls.from_dict(d, Path(path).parent)

    def to_dict(self, relative_to: str | Path | None = None) -> dict:
        """The plan as plain data; paths absolute, or relative to ``relative_to``."""

        def where(p: Path) -> str:
            return str(p) if relative_to is None else os.path.relpath(p, Path(relative_to).resolve())

        inputs = {}
        for k, v in self.inputs.items():
            if not isinstance(v, PathReference):
                raise ValueError(f"input {k!r} is an in-memory {type(v).__name__}; write it to a path first")
            inputs[k] = where(v.paths[0]) if len(v.paths) == 1 else [where(p) for p in v.paths]
        return {"inputs": inputs, "steps": [s.to_dict(where, self.folder) for s in self.steps]}

    def to_yaml(self, path: str | Path) -> None:
        """Write the plan to ``path``, its paths relative to the file."""
        Path(path).write_text(yaml.safe_dump(self.to_dict(relative_to=Path(path).parent), sort_keys=False))

    def check(self) -> list[Declaration]:
        """Check the whole plan from metadata and declarations, reading no data.

        Raises :class:`PlanError` listing every problem, else returns the bound steps.
        """
        decls, errors, _ = self._simulate({})
        if errors:
            raise PlanError("\n".join(errors))
        return decls

    def _simulate(self, pending: Mapping[Path, Fields]) -> tuple[list[Declaration], list[str], dict[Path, Fields]]:
        """Walk the plan on what is known of its inputs.

        ``pending`` are paths earlier plans will write, with their fields. Returns the bound steps, every problem, and
        the paths this plan writes.
        """
        errors: list[str] = []
        objs: dict[str, _Obj] = {}
        for name, src in self.inputs.items():
            if isinstance(src, PathReference):
                if missing := [str(p) for p in src.paths if not p.exists() and p not in pending]:
                    errors.append(f"input {name!r}: {missing} do not exist, and no earlier plan writes them")
                objs[name] = _Obj(type_of(PathReference), {ALL: ()}, src)
            else:
                objs[name] = _in_memory(type_of(type(src)), src)
        written: dict[Path, Fields] = {}
        decls = []
        for i, s in enumerate(self.steps, 1):
            try:
                decl = declare(s.step, s.params, s.impl, folder=self.folder)
            except (KeyError, TypeError, ValueError) as e:
                errors.append(f"step {i} ({s.name}): {e}")
                continue
            decls.append(decl)
            errors += [f"step {i} ({decl.label}): {e}" for e in _check_step(s, decl, objs, pending, written)]
        return decls, errors, written

    def run(self) -> dict[str, Any]:
        """Check, then run every step in memory and publish the targets. Returns the objects by name.

        In-memory inputs get the fields steps add, as a step called directly adds them; pass copies to keep the
        originals.
        """
        decls = self.check()
        state = dict(self.inputs)
        with _staging() as stage:
            for s, decl in zip(self.steps, decls, strict=True):
                targets = {k: Target(stage(p)) for k, p in decl.targets.items()}
                new = call(decl, {inp: state[s.inputs[inp]] for inp in decl.step.inputs}, targets)
                state.update({s.outputs.get(o, o): v for o, v in new.items()})
        return state


def _check_step(s: PlanStep, decl: Declaration, objs: dict[str, _Obj], pending, written) -> list[str]:
    st, errors = decl.step, []
    if extra := set(s.inputs) - set(st.inputs):
        errors.append(f"has no inputs {sorted(extra)}; its inputs are {list(st.inputs)}")
    if extra := set(s.outputs) - set(decl.new):
        errors.append(f"has no new outputs {sorted(extra)}; they are {list(decl.new)}")
    names = [s.inputs[i] for i in st.inputs if i in s.inputs]
    if len(set(names)) != len(names):
        errors.append("binds one object to two of its inputs")
    outs = [s.outputs.get(o, o) for o in decl.new]
    if len(set(outs)) != len(outs):
        errors.append("binds two outputs to one object")
    if clash := sorted(set(outs) & set(objs)):
        errors.append(f"new objects {clash} would take names in use; a name means one object, give it another")
    bound: dict[str, _Obj] = {}
    for inp, annotation in st.inputs.items():
        name = s.inputs.get(inp)
        if name is None:
            errors.append(f"input {inp!r} is not bound to an object")
            continue
        if name not in objs:
            errors.append(f"input {inp!r}: no object {name!r} (have {sorted(objs)})")
            continue
        obj, want = objs[name], type_of(annotation)
        if obj.value is not None and obj.type.fields is None and want.holds(obj.value):  # a list as list[Bag]
            obj = objs[name] = _in_memory(want, obj.value)
        if not (want.holds(obj.value) if obj.value is not None else _may_be(obj.type.cls, annotation)):
            hint = "; read it with a load step" if obj.ref is not None else ""
            errors.append(f"input {inp!r}: {name!r} is of type {obj.type.name}; the step takes {want.name}{hint}")
            continue
        bound[inp] = obj
        if want.fields is not None:
            if missing := [show(f) for f in decl.reads[inp] if not _has(obj.fields, f)]:
                errors.append(f"reads {missing} of {name!r}, which no input or earlier step provides")
            ws = decl.writes.get(inp, ())
            if clash := [show(w) for w in ws if any(within(h, w) or (h and within(w, h)) for h in obj.fields)]:
                errors.append(f"would overwrite {clash} of {name!r}")
        for sel, accepted in decl.accepts.get(inp, {}).items():
            for f in _expand(decl.reads[inp], obj):
                forms = obj.fields[f]
                if within(f, sel) and forms and ANY not in accepted and not set(forms) & set(accepted):
                    errors.append(f"input {inp!r}: {name!r}{show(f) if f else ''} is {forms}, expected {accepted}")

    stored: Fields | None = None
    if st.stored is not None and len(bound) == len(st.inputs):
        try:
            stored = _stored(decl, [bound[i] for i in st.inputs], pending)
        except (OSError, ValueError, KeyError, TypeError) as e:
            errors.append(str(e))
    for o, (cls, fields) in decl.new.items():
        t, produced = type_of(cls), decl.produces.get(o, {})
        if t.fields is None:
            have = {ALL: _forms(ALL, produced)}
        elif isinstance(fields, same_as):
            have = {f: _forms(f, produced) for f in bound[fields.name].fields} if fields.name in bound else {ALL: ()}
        elif stored is not None:
            if missing := [show(f) for f in fields if not _has(stored, f)]:
                errors.append(f"output {o!r}: {missing} are not stored")
            have = {h: forms for h, forms in stored.items() if any(within(h, f) for f in fields)}
        else:
            have = {f: _forms(f, produced) for f in fields}
        objs[s.outputs.get(o, o)] = _Obj(t, have)
    for inp, ws in decl.writes.items():
        if inp in bound:
            bound[inp].fields |= {w: _forms(w, decl.produces.get(inp, {})) for w in ws}

    for k, path in decl.targets.items():
        if _taken(path):
            errors.append(f"{k}: {path} exists; targets are written once")
        elif path in pending or path in written:
            errors.append(f"{k}: {path} is written twice")
        fields = {
            f: () for i, obj in bound.items() if type_of(st.inputs[i]).fields for f in _expand(decl.reads[i], obj)
        }
        written[path] = fields or {ALL: ()}
    return errors


def _expand(reads: tuple[Field, ...], obj: _Obj) -> list[Field]:
    """The fields of ``obj`` that ``reads`` take."""
    return [h for h in obj.fields if any(within(h, r) for r in reads)]


def _stored(decl: Declaration, inputs: list[_Obj], pending: Mapping[Path, Fields]) -> Fields | None:
    """The fields a load's output will have: from ``stored`` on existing paths, and from earlier plans' targets."""
    if any(obj.ref is None for obj in inputs):
        return None
    out: Fields = {}
    refs = []
    for obj in inputs:
        existing = tuple(p for p in obj.ref.paths if p.exists())  # type: ignore[union-attr]
        refs.append(PathReference(existing) if existing else None)
        for p in obj.ref.paths:  # type: ignore[union-attr]
            out |= pending.get(p, {}) if p not in existing else {}
    if all(r is not None for r in refs):
        out = decl.step.stored(*refs, **decl.params) | out  # type: ignore[misc]
    return out


@contextmanager
def _staging() -> Iterator[Callable[[Path], Path]]:
    """Stage targets next to their paths; publish them all when the block succeeds, else leave nothing."""
    staged: dict[Path, Path] = {}
    with ExitStack() as stack:

        def stage(path: Path) -> Path:
            path.parent.mkdir(parents=True, exist_ok=True)
            folder = stack.enter_context(TemporaryDirectory(prefix=f".{path.name}.partial-", dir=path.parent))
            staged[path] = Path(folder) / path.name
            return staged[path]

        yield stage
        published: list[Path] = []
        try:
            for final, tmp in staged.items():
                if tmp.is_symlink() or not (tmp.is_file() or tmp.is_dir()):
                    raise ValueError(f"nothing was written to {final}")
                if _taken(final):
                    raise FileExistsError(f"{final} exists")
                if tmp.is_file():
                    os.link(tmp, final)  # a hard link never replaces a concurrent writer's result
                else:
                    tmp.rename(final)
                published.append(final)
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
        d = yaml.safe_load(Path(path).read_text())
        folder = Path(path).parent
        if "plans" not in d:
            return cls({"main": Plan.from_dict(d, folder)})
        if extra := set(d) - {"plans"}:
            raise ValueError(f"a chain of several plans has only 'plans', not {sorted(extra)}")
        return cls({k: Plan.from_dict(p, folder) for k, p in d["plans"].items()})

    def to_yaml(self, path: str | Path) -> None:
        folder = Path(path).parent
        plans = {k: p.to_dict(relative_to=folder) for k, p in self.plans.items()}
        Path(path).write_text(yaml.safe_dump({"plans": plans}, sort_keys=False))

    def check(self, only: str | None = None) -> dict[str, list[Declaration]]:
        """Check every plan before anything runs.

        A plan's inputs are checked against what earlier plans write. With ``only``, that plan alone, whose inputs
        must exist.
        """
        if only is not None:
            if only not in self.plans:
                raise PlanError(f"no plan {only!r}; the plans are {list(self.plans)}")
            return {only: self.plans[only].check()}
        errors: list[str] = []
        out: dict[str, list[Declaration]] = {}
        pending: dict[Path, Fields] = {}
        for name, plan in self.plans.items():
            decls, problems, written = plan._simulate(pending)
            errors += [f"plan {name!r}: {e}" for e in problems]
            pending |= written
            out[name] = decls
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
