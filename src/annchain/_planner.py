"""The planner: a plan walked on what is known of its inputs, every problem found before anything runs."""

from __future__ import annotations

import functools
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from types import UnionType
from typing import TYPE_CHECKING, Any

from annchain._run import fields_of, input_problems
from annchain._step import BoundStep, bind
from annchain._types import InputPaths, RegisteredType, coerce_paths, is_paths, type_of
from annchain.fields import Field, same_fields_as
from annchain.fields.utils import field_is_under_any

if TYPE_CHECKING:
    from annchain._plan import Plan, PlanStep


class PlanError(ValueError):
    """Every problem the planner found, one per line."""


@dataclass(frozen=True)
class Known:
    """What the planner knows of an object's fields.

    ``fields`` are those listed; ``unlisted`` are prefixes whose fields are not known until the plan runs, such as what a
    write takes of an object seen only once it is read; with ``everything``, no field is known until then.
    """

    fields: frozenset[Field]
    unlisted: frozenset[Field] = frozenset()
    everything: bool = False

    def taken(self, reads: Iterable[Field], whole: bool = False) -> Known:
        """What ``reads`` take of the object; ``whole``: all of it."""
        if whole:
            return self
        reads = list(reads)
        unlisted = {r for r in reads if self.everything or field_is_under_any(r, self.unlisted)}
        return Known(
            frozenset(f for f in self.fields if field_is_under_any(f, reads)),
            frozenset(unlisted | {u for u in self.unlisted if field_is_under_any(u, reads)}),
        )

    def without(self, drop: Iterable[Field]) -> Known:
        """Without ``drop`` and the fields under them."""
        drop = list(drop)
        kept = lambda fs: frozenset(f for f in fs if not field_is_under_any(f, drop))
        return Known(kept(self.fields), kept(self.unlisted), self.everything)

    def __or__(self, other: Known) -> Known:
        return Known(self.fields | other.fields, self.unlisted | other.unlisted, self.everything or other.everything)


UNKNOWN = Known(frozenset(), everything=True)


@dataclass
class _Obj:
    type: RegisteredType
    known: Known
    ref: InputPaths | None = None
    value: Any = None
    """An in-memory input, typed by what reads it: a list may be a ``list[ad.AnnData]``."""


def _in_memory(t: RegisteredType, value: Any) -> _Obj:
    return _Obj(t, Known(frozenset(fields_of(t, value))), value=value)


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
            bound = bind(s.step, s.params, folder=plan.folder)
        except Exception as e:  # noqa: BLE001  # validate_params may raise anything: report it with the rest
            errors.append(f"step {i} ({s.name}): {e.args[0] if isinstance(e, KeyError) else e}")
            continue
        bound_steps.append(bound)
        errors += [f"step {i} ({bound.name}): {e}" for e in _check_step(s, bound, objs, pending, written)]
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
                obj = _Obj(want, _listed(want, ref, None if inp in bound.whole else bound.reads[inp], pending), ref)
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
        known = obj.known
        errors += input_problems(bound, inp, name, known.fields, known.unlisted, known.everything)
    for o, (cls, fields) in bound.outputs.items():
        t = type_of(cls)
        if t.handler is None:
            have = Known(frozenset())
        elif isinstance(fields, same_fields_as):
            src = fields.name
            have = given[src].known.taken(bound.reads[src], src in bound.whole) if src in given else UNKNOWN
            have = have.without(bound.dropped(fields))
        else:  # None: fields known once the step runs
            have = UNKNOWN if fields is None else Known(frozenset(fields))
        objs[s.outputs.get(o, o)] = _Obj(t, have)
    for inp, ws in bound.writes.items():
        if inp in given:
            old = given[inp].known
            given[inp].known = old | Known(frozenset(ws))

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
        read = [
            o.known.taken(bound.reads[i], i in bound.whole) for i, o in given.items() if type_of(st.inputs[i]).handler
        ]
        written[path] = functools.reduce(Known.__or__, read, Known(frozenset())) if read else UNKNOWN
    return errors


def _listed(
    t: RegisteredType, ref: InputPaths, reads: tuple[Field, ...] | None, pending: Mapping[Path, Known]
) -> Known:
    """The fields of files of type ``t``: of those that exist from its handler, of the rest from the plans writing them.

    The handler also selects ``reads`` of them (``None``: every field), which reads no data, so it refuses a read they
    cannot give before anything runs.
    """
    if t.handler is None:
        return Known(frozenset())
    existing = tuple(p for p in ref.paths if p.exists())
    out = Known(frozenset())
    if existing:
        t.handler.select(files := t.cls(existing), reads)
        out = Known(frozenset(t.handler.fields(files)))
    for k in (pending.get(p, UNKNOWN) for p in ref.paths if p not in existing):  # a missing path is reported already
        out |= k
    return out
