"""The planner: a plan walked on what is known of its inputs, every problem found before anything runs."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from types import UnionType
from typing import TYPE_CHECKING, Any

from annchain._run import fields_of, forms_by_field, input_problems
from annchain._step import BoundStep, bind
from annchain._types import InputPaths, RegisteredType, coerce_paths, forms_of, is_paths, type_of
from annchain.fields import ALL_FIELDS, Field, same_fields_as
from annchain.fields.utils import field_is_under, field_is_under_any, fields_under

if TYPE_CHECKING:
    from annchain._plan import Plan, PlanStep


class PlanError(ValueError):
    """Every problem the planner found, one per line."""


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


def checked(plan: Plan) -> list[BoundStep]:
    """The steps of ``plan`` bound; :class:`PlanError` lists every problem."""
    bound_steps, errors, _ = simulate(plan, {})
    if errors:
        raise PlanError("\n".join(errors))
    return bound_steps


def checked_chain(plans: Mapping[str, Plan]) -> dict[str, list[BoundStep]]:
    """The steps of each plan bound, checked against what earlier plans write; :class:`PlanError` lists every problem."""
    errors: list[str] = []
    out: dict[str, list[BoundStep]] = {}
    pending: dict[Path, Known] = {}
    for name, plan in plans.items():
        bound_steps, problems, written = simulate(plan, pending)
        errors += [f"plan {name!r}: {e}" for e in problems]
        pending |= written
        out[name] = bound_steps
    if errors:
        raise PlanError("\n".join(errors))
    return out


def simulate(plan: Plan, pending: Mapping[Path, Known]) -> tuple[list[BoundStep], list[str], dict[Path, Known]]:
    """Walk ``plan`` on what is known of its inputs.

    ``pending`` are paths earlier plans will write, with their fields. Returns the bound steps, every problem, and
    the paths this plan writes.
    """
    errors: list[str] = []
    objs: dict[str, _Obj] = {}
    for name, src in plan.inputs.items():
        if isinstance(src, InputPaths):
            if missing := [str(p) for p in src.paths if not p.exists() and p not in pending]:
                errors.append(f"input {name!r}: {missing} do not exist, and no earlier plan writes them")
            objs[name] = _Obj(type_of(type(src)), UNKNOWN, src)
        else:
            objs[name] = _in_memory(type_of(type(src)), src)
    written: dict[Path, Known] = {}
    bound_steps = []
    for i, s in enumerate(plan.steps, 1):
        try:
            bound = bind(s.step, s.params, s.impl, folder=plan.folder)
        except Exception as e:  # noqa: BLE001  # a check hook may raise anything: report it with the rest
            errors.append(f"step {i} ({s.name}): {e}")
            continue
        bound_steps.append(bound)
        errors += [f"step {i} ({bound.label}): {e}" for e in _check_step(s, bound, objs, pending, written)]
    return bound_steps, errors, written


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
        if _taken(path) and k not in bound.overwrite_targets:
            errors.append(f"{k}: {path} exists; targets are written once, unless marked overwrite")
        elif path in pending or path in written:
            errors.append(f"{k}: {path} is written twice")
        elif nested := [p for p in (*pending, *written) if path.is_relative_to(p) or p.is_relative_to(path)]:
            errors.append(f"{k}: {path} and {nested[0]}, also written, are nested")
        elif inside := [n for n, o in objs.items() if o.ref and any(path.is_relative_to(p) for p in o.ref.paths)]:
            errors.append(f"{k}: {path} is inside input {inside[0]!r}; a plan does not write to its inputs")
        elif holds := [n for n, o in objs.items() if o.ref and any(p.is_relative_to(path) for p in o.ref.paths)]:
            errors.append(f"{k}: {path} holds input {holds[0]!r}; a plan does not write to its inputs")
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
