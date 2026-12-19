"""The planner: a plan walked on what is known of its inputs, every problem found before anything runs."""

from __future__ import annotations

import functools
import operator
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import UnionType
from typing import TYPE_CHECKING, Any

from annchain_core._run import ExpectedFields, fields_of, input_problems, lacking
from annchain_core._step import BoundStep, bind
from annchain_core._types import InputPaths, RegisteredType, coerce_paths, is_paths, parse_path, type_of
from annchain_core.fields import SameFieldsAs
from annchain_core.fields.utils import format_field

if TYPE_CHECKING:
    from annchain_core._plan import Plan, PlanStep


class PlanError(ValueError):
    """Every problem the planner found, one per line."""


@dataclass
class _PlanObject:
    type: RegisteredType
    expected: ExpectedFields
    input_paths: InputPaths | None = None
    value: Any = None
    """An in-memory input."""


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


@dataclass
class Lifetime:
    """Last use of an object and its field prefixes. The empty prefix covers a whole-object read."""

    last: int = -1
    settled: int = -1
    prefixes: dict[tuple, int] = field(default_factory=dict)
    write_parents: dict[tuple, int] = field(default_factory=dict)
    returned: tuple[tuple, ...] = ()

    def needed(self, path: tuple, after: int) -> bool:
        """Check each prefix of this field, independently of how many other fields the plan uses."""
        return self.write_parents.get(path, -1) > after or any(
            self.prefixes.get(path[:n], -1) > after for n in range(1, len(path) + 1)
        )


def lifetimes(plan: Plan, steps: list[BoundStep]) -> dict[str, Lifetime]:
    """Compute last uses from bound paths, including each collection member and renamed output."""
    lives = {name: Lifetime() for name in plan.inputs}
    types = {name: type(value) for name, value in plan.inputs.items()}
    for i, (spec, bound) in enumerate(zip(plan.steps, steps, strict=True)):
        for out, (cls, _) in bound.outputs.items():
            name = spec.outputs.get(out, out)
            lives[name] = Lifetime(settled=i)
            types[name] = cls
        for inp, binding in spec.inputs.items():
            for name in object_names(binding):
                life = lives[name]
                life.last = i
                for path in ((),) if inp in bound.reads_whole else bound.reads[inp]:
                    life.prefixes[path] = i
                if inp in bound.writes:
                    life.settled = i
                    # An existing field above or below a write would fail the runtime overwrite check.
                    for path in bound.writes[inp]:
                        life.prefixes[path] = i
                        for n in range(1, len(path)):
                            life.write_parents[path[:n]] = i
    for name, fields in plan.returns.items():
        life = lives[name]
        life.last = len(steps)
        if fields is None:
            life.prefixes[()] = life.last
        else:
            handler = type_of(types[name]).handler
            assert handler is not None
            life.returned = tuple(parse_path(handler, f) for f in fields)
            life.prefixes.update(dict.fromkeys(life.returned, life.last))
    return lives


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
    for name, fields in plan.returns.items():
        errors += _return_problems(name, fields, objs)
    return bound_steps, errors, new_targets


def _return_problems(name: str, fields: Sequence | None, objs: dict[str, _PlanObject]) -> list[str]:
    """What stops the plan from returning ``fields`` (``None``: the object itself) of the object ``name`` once it ends."""
    if name not in objs:
        return [f"returns {name!r}, which no input or step makes (have {sorted(objs)})"]
    obj = objs[name]
    if fields is None:
        return []
    if obj.type.handler is None or is_paths(obj.type.cls):
        return [f"returns fields of {name!r}, of type {obj.type.name}, which is returned whole; give null"]
    if len(fields) == 0:
        return [f"returns no fields of {name!r}; give null for the whole object"]
    try:
        parsed = [parse_path(obj.type.handler, f) for f in fields]
    except Exception as e:  # noqa: BLE001  # the type's handler may raise anything: report it with the rest
        return [f"returns {name!r}: {e}"]
    if any(len(f) == 0 for f in parsed):
        return [f"returns [] of {name!r}, which is no field; give null for the whole object"]
    if missing := lacking(parsed, obj.expected):
        return [f"returns {list(map(format_field, missing))} of {name!r}, which no input or step provides"]
    return []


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
    given: dict[str, list[_PlanObject]] = {}
    for inp, annotation in st.inputs.items():
        bound_to = s.inputs.get(inp)
        if bound_to is None:
            errors.append(f"input {inp!r} is not bound to an object")
            continue
        if inp in st.collections:
            if not isinstance(bound_to, Mapping) or len(bound_to) == 0 or not all(map(_is_name, bound_to.items())):
                errors.append(
                    f"input {inp!r} takes several objects: bind it to {{member: object, ...}}, not {bound_to!r}"
                )
                continue
            names = list(bound_to.values())
        elif not isinstance(bound_to, str):
            errors.append(f"input {inp!r} takes one object, by name, not {bound_to!r}")
            continue
        else:
            names = [bound_to]
        given[inp] = []
        for name in names:
            if (obj := _input_object(inp, name, annotation, bound, objs, earlier_targets, errors)) is not None:
                given[inp].append(obj)
    for o, (cls, fields) in bound.outputs.items():
        t = type_of(cls)
        if t.handler is None:
            have = ExpectedFields()
        elif isinstance(fields, SameFieldsAs):
            src = fields.name
            have = (
                given[src][0].expected.select(bound.selected(src))
                if given.get(src)
                else ExpectedFields(all_unknown=True)
            )
            have = have.drop(bound.dropped(fields))
        else:  # None: fields known once the step runs
            have = ExpectedFields(all_unknown=True) if fields is None else ExpectedFields.declared(fields)
        objs[s.outputs.get(o, o)] = _PlanObject(t, have)
    for inp, ws in bound.writes.items():
        for obj in given.get(inp, []):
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
            o.expected.select(bound.selected(i)) for i, os in given.items() if type_of(st.inputs[i]).handler for o in os
        ]
        new_targets[path] = functools.reduce(operator.or_, read) if read else ExpectedFields(all_unknown=True)
    return errors


def object_names(bound_to: Any) -> list[str]:
    """The objects an input is bound to: one name, or the names of its members."""
    return [v for v in (bound_to.values() if isinstance(bound_to, Mapping) else [bound_to]) if isinstance(v, str)]


def _is_name(item: tuple[Any, Any]) -> bool:
    return all(isinstance(x, str) and x for x in item)


def _input_object(
    inp: str, name: str, annotation: Any, bound: BoundStep, objs, earlier_targets, errors: list[str]
) -> _PlanObject | None:
    """The object ``name`` as input ``inp`` (or one of its members) of type ``annotation``; problems go to ``errors``."""
    if name not in objs:
        errors.append(f"input {inp!r}: no object {name!r} (have {sorted(objs)})")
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
    reads: tuple[tuple, ...] | None,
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
