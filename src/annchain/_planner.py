"""The planner: a plan walked on what is known of its inputs, every problem found before anything runs."""

from __future__ import annotations

import functools
import operator
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import UnionType
from typing import TYPE_CHECKING, Any

from annchain._run import ExpectedFields, fields_of, input_problems
from annchain._step import BoundStep, bind
from annchain._types import InputPaths, RegisteredType, coerce_paths, is_paths, type_of
from annchain.fields import Field, SameFieldsAs

if TYPE_CHECKING:
    from annchain._plan import Plan, PlanStep


class PlanError(ValueError):
    """Every problem the planner found, one per line."""


@dataclass
class _PlanObject:
    type: RegisteredType
    expected: ExpectedFields
    input_paths: InputPaths | None = None
    value: Any = None
    """An in-memory input."""
    members: dict[Any, _PlanObject] | None = None
    """For an object of several (a step's dict output), each member; ``None`` until the step runs."""
    several: bool = False


def _may_be(cls: Any, annotation: Any) -> bool:
    """Whether a value of ``cls`` (a class or a union) may be an ``annotation``; the step checks it when it runs."""
    members = cls.__args__ if isinstance(cls, UnionType) else (cls,)
    return cls == annotation or (
        isinstance(annotation, type) and any(isinstance(c, type) and issubclass(c, annotation) for c in members)
    )


def _exists(path: Path) -> bool:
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
    earlier_targets: dict[Path, ExpectedFields] = {}
    for name, plan in plans.items():
        bound_steps, problems, new_targets = simulate(plan, earlier_targets)
        errors += [f"plan {name!r}: {e}" for e in problems]
        earlier_targets |= new_targets
        out[name] = bound_steps
    if errors:
        raise PlanError("\n".join(errors))
    return out


def simulate(
    plan: Plan, earlier_targets: Mapping[Path, ExpectedFields]
) -> tuple[list[BoundStep], list[str], dict[Path, ExpectedFields]]:
    """Walk ``plan`` on what is known of its inputs.

    ``earlier_targets`` are paths earlier plans will write, with their fields. Returns the bound steps, every problem, and
    the paths this plan writes.
    """
    errors: list[str] = []
    objs: dict[str, _PlanObject] = {}
    for name, src in plan.inputs.items():
        if isinstance(src, InputPaths):
            if missing := [str(p) for p in src.paths if not p.exists() and p not in earlier_targets]:
                errors.append(f"input {name!r}: {missing} do not exist, and no earlier plan writes them")
            objs[name] = _PlanObject(type_of(type(src)), ExpectedFields(all_unknown=True), src)
        else:
            t = type_of(type(src))
            if t.handler is not None and (same := [n for n, o in objs.items() if o.value is src]):
                errors.append(f"inputs {same[0]!r} and {name!r} are one value; give it once")
            objs[name] = _PlanObject(t, ExpectedFields(frozenset(fields_of(t, src))), value=src)
    new_targets: dict[Path, ExpectedFields] = {}
    bound_steps = []
    for i, s in enumerate(plan.steps, 1):
        try:
            bound = bind(s.step, s.params, folder=plan.folder)
        except Exception as e:  # noqa: BLE001  # validate_params may raise anything: report it with the rest
            errors.append(f"step {i} ({s.name}): {e.args[0] if isinstance(e, KeyError) else e}")
            continue
        bound_steps.append(bound)
        errors += [f"step {i} ({bound.name}): {e}" for e in _check_step(s, bound, objs, earlier_targets, new_targets)]
    return bound_steps, errors, new_targets


def _check_step(s: PlanStep, bound: BoundStep, objs: dict[str, _PlanObject], earlier_targets, new_targets) -> list[str]:
    st, errors = bound.step, []
    if extra := set(s.inputs) - set(st.inputs):
        errors.append(f"has no inputs {sorted(extra)}; its inputs are {list(st.inputs)}")
    if extra := set(s.outputs) - set(bound.outputs):
        errors.append(f"has no new outputs {sorted(extra)}; they are {list(bound.outputs)}")
    names = [n for i in st.inputs if i in s.inputs for n in object_names(s.inputs[i])]
    if len(set(names)) != len(names):
        errors.append("binds one object to two of its inputs or members")
    outs = [s.outputs.get(o, o) for o in bound.outputs]
    if len(set(outs)) != len(outs):
        errors.append("binds two outputs to one object")
    if clash := sorted(set(outs) & set(objs)):
        errors.append(f"new objects {clash} would reuse names in use")
    given: dict[str, dict[Any, _PlanObject]] = {}  # input -> member (None: of one object) -> object
    unknown: set[str] = set()  # collection inputs whose members are known only once an earlier step runs
    for inp, annotation in st.inputs.items():
        bound_to = s.inputs.get(inp)
        if bound_to is None:
            errors.append(f"input {inp!r} is not bound to an object")
            continue
        if isinstance(bound_to, str) and bound_to in objs and objs[bound_to].several:  # a step's output of several
            if inp in st.collections:
                given[inp] = _members_as_input(inp, bound_to, annotation, bound, objs[bound_to], errors)
                if objs[bound_to].members is None:
                    unknown.add(inp)
            else:
                errors.append(f"input {inp!r} takes one object; {bound_to!r} is several")
            continue
        if inp in st.collections:
            if not isinstance(bound_to, Mapping) or len(bound_to) == 0 or not all(map(_is_name, bound_to.items())):
                errors.append(
                    f"input {inp!r} takes several objects: bind it to {{member: object, ...}}, or to an output of "
                    f"several, not {bound_to!r}"
                )
                continue
            bound_names: dict[Any, str] = dict(bound_to)
        elif not isinstance(bound_to, str):
            errors.append(f"input {inp!r} takes one object, by name, not {bound_to!r}")
            continue
        else:
            bound_names = {None: bound_to}
        given[inp] = {}
        for member, name in bound_names.items():
            if (obj := _input_object(inp, name, annotation, bound, objs, earlier_targets, errors)) is not None:
                given[inp][member] = obj
    for o, (cls, fields) in bound.outputs.items():
        t = type_of(cls)
        if o in st.output_collections:
            members = None  # known once the step runs
            if isinstance(fields, SameFieldsAs) and fields.name in given and fields.name not in unknown:
                drop = bound.dropped(fields)
                members = {
                    k: _PlanObject(t, m.expected.select(bound.selected(fields.name)).drop(drop))
                    for k, m in given[fields.name].items()
                }
            objs[s.outputs.get(o, o)] = _PlanObject(t, ExpectedFields(), members=members, several=True)
            continue
        if t.handler is None:
            have = ExpectedFields()
        elif isinstance(fields, SameFieldsAs):
            src = fields.name
            have = (
                given[src][None].expected.select(bound.selected(src))
                if given.get(src)
                else ExpectedFields(all_unknown=True)
            )
            have = have.drop(bound.dropped(fields))
        else:  # None: fields known once the step runs
            have = ExpectedFields(all_unknown=True) if fields is None else ExpectedFields.declared(fields)
        objs[s.outputs.get(o, o)] = _PlanObject(t, have)
    for inp, ws in bound.writes.items():
        for obj in given.get(inp, {}).values():
            obj.expected |= ExpectedFields.declared(ws)

    for k, path in bound.targets.items():
        if _exists(path) and k not in bound.overwrite_targets:
            errors.append(f"{k}: {path} exists; targets are written once, unless marked overwrite")
        elif path in earlier_targets or path in new_targets:
            errors.append(f"{k}: {path} is written twice")
        elif nested := [
            p for p in (*earlier_targets, *new_targets) if path.is_relative_to(p) or p.is_relative_to(path)
        ]:
            errors.append(f"{k}: {path} and {nested[0]}, also written, are nested")
        elif inside := [
            n for n, o in objs.items() if o.input_paths and any(path.is_relative_to(p) for p in o.input_paths.paths)
        ]:
            errors.append(f"{k}: {path} is inside input {inside[0]!r}; a plan does not write to its inputs")
        elif holds := [
            n for n, o in objs.items() if o.input_paths and any(p.is_relative_to(path) for p in o.input_paths.paths)
        ]:
            errors.append(f"{k}: {path} holds input {holds[0]!r}; a plan does not write to its inputs")
        read = [
            o.expected.select(bound.selected(i))
            for i, os in given.items()
            if type_of(st.inputs[i]).handler
            for o in os.values()
        ] + [ExpectedFields(all_unknown=True) for i in unknown if type_of(st.inputs[i]).handler]
        new_targets[path] = functools.reduce(operator.or_, read) if read else ExpectedFields(all_unknown=True)
    return errors


def object_names(bound_to: Any) -> list[str]:
    """The objects an input is bound to: one name, or the names of its members."""
    return [v for v in (bound_to.values() if isinstance(bound_to, Mapping) else [bound_to]) if isinstance(v, str)]


def _is_name(item: tuple[Any, Any]) -> bool:
    return all(isinstance(x, str) and x for x in item)


def _members_as_input(
    inp: str, name: str, annotation: Any, bound: BoundStep, several: _PlanObject, errors: list[str]
) -> dict[Any, _PlanObject]:
    """The members of the object of several ``name``, as the collection input ``inp``; none if not known yet."""
    if not _may_be(several.type.cls, annotation):
        errors.append(f"input {inp!r}: {name!r} holds {several.type.name}; the step takes {type_of(annotation).name}")
        return {}
    for k, m in (several.members or {}).items():
        errors += input_problems(bound, inp, f"{name}[{k}]", m.expected)
    return dict(several.members or {})


def _input_object(
    inp: str, name: str, annotation: Any, bound: BoundStep, objs, earlier_targets, errors: list[str]
) -> _PlanObject | None:
    """The object ``name`` as input ``inp`` (or one of its members) of type ``annotation``; problems go to ``errors``."""
    if name not in objs:
        errors.append(f"input {inp!r}: no object {name!r} (have {sorted(objs)})")
        return None
    if objs[name].several:
        errors.append(f"input {inp!r}: {name!r} is several objects; bind the input to it by name, not as a member")
        return None
    obj, want = objs[name], type_of(annotation)
    if obj.input_paths is not None and want.holds(paths := coerce_paths(want, obj.input_paths)):
        try:
            obj = _PlanObject(
                want,
                _fields_of_files(want, paths, bound.selected(inp), earlier_targets),
                paths,
            )
        except Exception as e:  # noqa: BLE001  # the type's handler may raise anything: report it with the rest
            errors.append(f"input {inp!r}: {name!r}: {e}")
            return None
    if not (want.holds(obj.value) if obj.value is not None else _may_be(obj.type.cls, annotation)):
        hint = (
            "; read it with a load step"
            if obj.input_paths is not None
            else "; give a path as InputPaths(...)"
            if is_paths(want.cls)
            else ""
        )
        errors.append(f"input {inp!r}: {name!r} is of type {obj.type.name}; the step takes {want.name}{hint}")
        return None
    errors += input_problems(bound, inp, name, obj.expected)
    return obj


def _fields_of_files(
    t: RegisteredType,
    paths: InputPaths,
    reads: tuple[Field, ...] | None,
    earlier_targets: Mapping[Path, ExpectedFields],
) -> ExpectedFields:
    """The fields of files of type ``t``: of those that exist from its handler, of the rest from the plans writing them.

    The handler also selects ``reads`` of them (``None``: every field), which reads no data, so it refuses a read they
    cannot give before anything runs.
    """
    if t.handler is None:
        return ExpectedFields()
    existing = tuple(p for p in paths.paths if p.exists() and p not in earlier_targets)  # an overwrite: not yet
    out = ExpectedFields()
    if existing:
        t.handler.select(files := t.cls(existing), reads)
        out = ExpectedFields(frozenset(t.handler.fields(files)))
    for k in (
        earlier_targets.get(p, ExpectedFields(all_unknown=True)) for p in paths.paths if p not in existing
    ):  # a missing path is reported already
        out |= k
    return out
