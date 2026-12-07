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

from annchain._run import call, input_problems
from annchain._step import BoundStep, Step, _path, _plain, bind, get_step
from annchain._types import InputPaths, OutputPath, RegisteredType, coerce_paths, forms_of, is_paths, type_of
from annchain.fields import ALL_FIELDS, Field, same_fields_as
from annchain.fields.utils import field_is_under, field_is_under_any, fields_not_provided, format_field

Known = dict[Field, tuple[str, ...]]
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
        """The step as plain data, its implementation and every parameter named, defaults too.

        The file then runs the same once other implementations or defaults appear. Target paths, relative to
        ``folder``, are written by ``where``.
        """
        s = get_step(self.step)
        decl = bind(s, self.params, self.impl, folder=folder)
        for what, fn in (("step", s.fn), ("implementation", decl.impl.fn)):
            if fn.__module__ == "__main__":
                raise ValueError(
                    f"{what} {decl.label!r} is defined in __main__; a plan using it cannot rerun elsewhere"
                )
        out: dict[str, Any] = {"step": self.name, "inputs": self.inputs}
        out |= {"outputs": self.outputs} if self.outputs else {}
        out["impl"] = decl.impl.name
        for p in s._params:
            if p.name in s.targets and decl.params[p.name] is not None:
                out[p.name] = where(decl.params[p.name])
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
    fields: Known
    ref: InputPaths | None = None
    value: Any = None
    """An in-memory input, typed by what reads it: a list may be a ``list[ad.AnnData]``."""


def _in_memory(t: RegisteredType, value: Any) -> _Obj:
    fields = t.handler.fields(value) if t.handler is not None else {ALL_FIELDS: value}
    return _Obj(t, {f: forms_of(el) for f, el in fields.items()}, value=value)


def _has(fields: Known, f: Field) -> bool:
    """Whether ``f`` is among ``fields``, or may be: ``ALL_FIELDS`` among them means the fields are unknown."""
    return f == ALL_FIELDS or ALL_FIELDS in fields or not fields_not_provided([f], fields)


def _forms(f: Field, produced: Mapping[Field, tuple[str, ...]]) -> tuple[str, ...]:
    forms = next(
        (ids for sel, ids in sorted(produced.items(), key=lambda kv: -len(kv[0])) if field_is_under(f, sel)), ()
    )
    return forms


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

    def check(self) -> list[BoundStep]:
        """Check the whole plan from metadata and declarations, reading no data.

        Raises :class:`PlanError` listing every problem, else returns the bound steps.
        """
        decls, errors, _ = self._simulate({})
        if errors:
            raise PlanError("\n".join(errors))
        return decls

    def _simulate(self, pending: Mapping[Path, Known]) -> tuple[list[BoundStep], list[str], dict[Path, Known]]:
        """Walk the plan on what is known of its inputs.

        ``pending`` are paths earlier plans will write, with their fields. Returns the bound steps, every problem, and
        the paths this plan writes.
        """
        errors: list[str] = []
        objs: dict[str, _Obj] = {}
        for name, src in self.inputs.items():
            if isinstance(src, InputPaths):
                if fields_not_provided := [str(p) for p in src.paths if not p.exists() and p not in pending]:
                    errors.append(
                        f"input {name!r}: {fields_not_provided} do not exist, and no earlier plan writes them"
                    )
                objs[name] = _Obj(type_of(type(src)), {ALL_FIELDS: ()}, src)
            else:
                objs[name] = _in_memory(type_of(type(src)), src)
        written: dict[Path, Known] = {}
        decls = []
        for i, s in enumerate(self.steps, 1):
            try:
                decl = bind(s.step, s.params, s.impl, folder=self.folder)
            except Exception as e:  # noqa: BLE001  # a check hook may raise anything: report it with the rest
                errors.append(f"step {i} ({s.name}): {e}")
                continue
            decls.append(decl)
            errors += [f"step {i} ({decl.label}): {e}" for e in _check_step(s, decl, objs, pending, written)]
        return decls, errors, written

    def run(self, keep: Iterable[str] | None = None) -> dict[str, Any]:
        """Check, then run every step in memory and publish the targets.

        Returns the objects named in ``keep``, by default those the last step makes. Every other object is dropped
        after the last step that reads it, so what nothing else holds is freed as the plan runs. In-memory inputs get
        the fields steps add, as a step called directly adds them; pass copies to keep the originals.
        """
        decls = self.check()
        made = [[s.outputs.get(o, o) for o in decl.new] for s, decl in zip(self.steps, decls, strict=True)]
        keep = set(made[-1] if keep is None and made else keep or ())
        if unknown := sorted(keep - set(self.inputs) - {n for names in made for n in names}):
            raise ValueError(f"run keeps {unknown}, which the plan does not have")
        last = {name: i for i, s in enumerate(self.steps) for name in s.inputs.values()}
        state = dict(self.inputs)
        with _staging() as stage:
            for i, (s, decl) in enumerate(zip(self.steps, decls, strict=True)):
                targets = {k: OutputPath(stage(p)) for k, p in decl.targets.items()}
                values = {inp: state[s.inputs[inp]] for inp in decl.step.inputs}
                state.update({s.outputs.get(o, o): v for o, v in call(decl, values, targets).items()})
                del values
                for name in [n for n in state if n not in keep and last.get(n, -1) <= i]:
                    del state[name]
        return state


def _check_step(s: PlanStep, decl: BoundStep, objs: dict[str, _Obj], pending, written) -> list[str]:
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
        errors.append(f"new objects {clash} would reuse names in use")
    bound: dict[str, _Obj] = {}
    forms: dict[str, dict[Field, tuple[str, ...] | None]] = {}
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
                obj = _Obj(want, _listed(want, ref, pending), ref)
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
        bound[inp] = obj
        if want.handler is None and obj.type.handler is not None:  # a fielded value taken whole
            seen = {ALL_FIELDS: forms_of(obj.value) if obj.value is not None else None}
        else:  # () is forms not known yet: a value's own fields always have one
            seen = {f: ids or None for f, ids in obj.fields.items()}
        errors += input_problems(decl, inp, name, seen)
        forms[inp] = seen
    if len(forms) == len(st.inputs):
        try:
            decl = decl.with_input_forms(forms)
        except Exception as e:  # noqa: BLE001  # the implementation's own code: report it with the rest
            errors.append(str(e))

    stored: Known | None = None
    if st.stored is not None and len(bound) == len(st.inputs):
        try:
            stored = _stored(decl, [bound[i] for i in st.inputs], pending)
        except Exception as e:  # noqa: BLE001  # the step's own hook: report it with the rest
            errors.append(str(e))
    for o, (cls, fields) in decl.new.items():
        t, produced = type_of(cls), decl.produces.get(o, {})
        if t.handler is None:
            have = {ALL_FIELDS: _forms(ALL_FIELDS, produced)}
        elif isinstance(fields, same_fields_as):
            have = (
                {f: _forms(f, produced) for f in _expand(decl.reads[fields.name], bound[fields.name])}
                if fields.name in bound
                else {ALL_FIELDS: ()}
            )
        elif stored is not None:
            if absent := [format_field(f) for f in fields if not _has(stored, f)]:
                errors.append(f"output {o!r}: {absent} are not stored")
            have = {h: forms for h, forms in stored.items() if field_is_under_any(h, fields)}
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
        elif nested := [p for p in (*pending, *written) if path.is_relative_to(p) or p.is_relative_to(path)]:
            errors.append(f"{k}: {path} and {nested[0]}, also written, are nested")
        elif inside := [n for n, o in objs.items() if o.ref and any(path.is_relative_to(p) for p in o.ref.paths)]:
            errors.append(f"{k}: {path} is inside input {inside[0]!r}; a plan does not write to its inputs")
        fields = {
            f: ()
            for i, obj in bound.items()
            if type_of(st.inputs[i]).handler is not None
            for f in _expand(decl.reads[i], obj)
        }
        written[path] = fields or {ALL_FIELDS: ()}
    return errors


def _listed(t: RegisteredType, ref: InputPaths, pending: Mapping[Path, Known]) -> Known:
    """The fields of files of type ``t``: of those that exist from its handler, of the rest from the plans writing them."""
    if t.handler is None:
        return {ALL_FIELDS: ()}
    existing = tuple(p for p in ref.paths if p.exists())
    out = {f: forms_of(el) for f, el in t.handler.fields(t.cls(existing)).items()} if existing else {}
    for p in ref.paths:
        out |= {} if p in existing else pending.get(p, {ALL_FIELDS: ()})  # a missing path is reported already
    return out


def _expand(reads: tuple[Field, ...], obj: _Obj) -> list[Field]:
    """The fields of ``obj`` that ``reads`` take; of an object whose fields are unknown, also ``reads`` themselves."""
    known = [h for h in obj.fields if field_is_under_any(h, reads)]
    return known + [r for r in reads if r not in known] if ALL_FIELDS in obj.fields else known


def _stored(decl: BoundStep, inputs: list[_Obj], pending: Mapping[Path, Known]) -> Known | None:
    """The fields a load's output will have: from ``stored`` on existing paths, and from earlier plans' targets."""
    if any(obj.ref is None for obj in inputs):
        return None
    out: Known = {}
    refs = []
    for obj in inputs:
        existing = tuple(p for p in obj.ref.paths if p.exists())  # type: ignore[union-attr]
        refs.append(InputPaths(existing))
        for p in obj.ref.paths:  # type: ignore[union-attr]
            out |= pending.get(p, {}) if p not in existing else {}
    if any(r.paths for r in refs):
        out = decl.step.stored(*refs, **decl.params) | out  # type: ignore[misc]
    return out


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

    def check(self, only: str | None = None) -> dict[str, list[BoundStep]]:
        """Check every plan before anything runs.

        A plan's inputs are checked against what earlier plans write. With ``only``, that plan alone, whose inputs
        must exist.
        """
        if only is not None:
            if only not in self.plans:
                raise PlanError(f"no plan {only!r}; the plans are {list(self.plans)}")
            return {only: self.plans[only].check()}
        errors: list[str] = []
        out: dict[str, list[BoundStep]] = {}
        pending: dict[Path, Known] = {}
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
            self.plans[name].run(keep=())
        return ran
