"""The planner: a plan walked on what is known of its inputs, every problem found before anything runs."""

from __future__ import annotations

import functools
import operator
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import UnionType
from typing import TYPE_CHECKING, Any

from annchain_core._run import ExpectedFields, input_problems, lacking
from annchain_core._step import BoundStep, bind
from annchain_core._types import InputPaths, RegisteredType, coerce_paths, is_paths, parse_path, type_of
from annchain_core.fields import SameFieldsAs
from annchain_core.fields.utils import format_field

if TYPE_CHECKING:
    from annchain_core._plan import Plan, PlanStep, Preflight


class PlanError(ValueError):
    """Every problem the planner found, one per line."""


@dataclass
class _PlanObject:
    type: RegisteredType
    expected: ExpectedFields
    input_paths: InputPaths | None = None
    value: object = None
    """An in-memory input."""


def _exists(path: Path) -> bool:
    return path.exists() or path.is_symlink()


Returns = dict[str, tuple[tuple, ...] | None]


def checked(
    plan: Plan, preflight: Preflight | None = None, *, bindings: Sequence[BoundStep] | None = None
) -> tuple[list[BoundStep], Returns]:
    """Bound steps and parsed returns. :class:`PlanError` lists every problem."""
    bound_steps, errors, _, returns = simulate(plan, {}, bindings)
    if errors:
        raise PlanError("\n".join(errors))
    if preflight is not None:
        preflight(plan, bound_steps)
    return bound_steps, returns


# Future reads and writes. An empty prefix reads everything. None drops the object.
Needs = tuple[frozenset[tuple], frozenset[tuple]]
Keep = dict[str, Needs | None]


def keep_after(plan: Plan, steps: list[BoundStep], returns: Returns) -> tuple[Keep, list[Keep]]:
    """Work backwards from returns. Record only the objects touched by each step."""
    empty: Needs = frozenset(), frozenset()
    needed: dict[str, Needs] = {
        name: (frozenset({()}) if fields is None else frozenset(fields), frozenset())
        for name, fields in returns.items()
    }
    keep: list[Keep] = [{} for _ in steps]
    for i in reversed(range(len(steps))):
        spec, bound = plan.steps[i], steps[i]
        for out in bound.outputs:
            name = spec.outputs.get(out, out)
            keep[i][name] = needed.pop(name, None)
        for inp, binding in spec.inputs.items():
            for name in object_names(binding):
                keep[i][name] = needed.get(name)
                reads, writes = needed.get(name, empty)
                paths = ((),) if inp in bound.reads_whole else bound.reads[inp]
                needed[name] = reads.union(paths), writes.union(bound.writes.get(inp, ()))
    return {name: needed.get(name) for name in plan.inputs}, keep


def checked_chain(plans: Mapping[str, Plan], preflight: Preflight | None) -> dict[str, list[BoundStep]]:
    """The steps of each plan bound, checked against what earlier plans write; :class:`PlanError` lists every problem."""
    errors: list[str] = []
    out: dict[str, list[BoundStep]] = {}
    earlier_targets: dict[Path, ExpectedFields] = {}
    for name, plan in plans.items():
        bound_steps, problems, new_targets, _ = simulate(plan, earlier_targets)
        errors += [f"plan {name!r}: {e}" for e in problems]
        earlier_targets |= new_targets
        out[name] = bound_steps
    if not errors and preflight is not None:
        for name, steps in out.items():
            try:
                preflight(plans[name], steps)
            except PlanError as e:
                errors.extend(f"plan {name!r}: {line}" for line in str(e).split("\n"))
    if errors:
        raise PlanError("\n".join(errors))
    return out


def simulate(
    plan: Plan, earlier_targets: Mapping[Path, ExpectedFields], bindings: Sequence[BoundStep] | None = None
) -> tuple[list[BoundStep], list[str], dict[Path, ExpectedFields], Returns]:
    """Walk ``plan`` on what is known of its inputs.

    ``earlier_targets`` are paths earlier plans will write, with their fields. Returns the bound steps, every problem, and
    the paths this plan writes and the parsed returns.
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
            objs[name] = _PlanObject(t, ExpectedFields.from_value(t, src), value=src)
    new_targets: dict[Path, ExpectedFields] = {}
    bound_steps = []
    for i, s in enumerate(plan.steps, 1):
        try:
            bound = bindings[i - 1] if bindings is not None else bind(s.step, s.params, folder=plan.folder)
        except Exception as e:  # noqa: BLE001  # validate_params may raise anything: report it with the rest
            errors.append(f"step {i} ({s.name}): {e.args[0] if isinstance(e, KeyError) else e}")
            continue
        bound_steps.append(bound)
        errors += [f"step {i} ({bound.name}): {e}" for e in _check_step(s, bound, objs, earlier_targets, new_targets)]
    returns: Returns = {}
    for name, fields in plan.returns.items():
        errors += _return_problems(name, fields, objs, returns)
    return bound_steps, errors, new_targets, returns


def _return_problems(name: str, fields: Sequence | None, objs: dict[str, _PlanObject], returns: Returns) -> list[str]:
    """What stops the plan from returning ``fields`` (``None``: the object itself) of the object ``name`` once it ends."""
    if name not in objs:
        return [f"returns {name!r}, which no input or step makes (have {sorted(objs)})"]
    obj = objs[name]
    if fields is None:
        returns[name] = None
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
    returns[name] = tuple(parsed)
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
            if (
                not isinstance(bound_to, Mapping)
                or len(bound_to) == 0
                or not all(isinstance(x, str) and x for item in bound_to.items() for x in item)
            ):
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

    # A target sees the reads. The step's returned writes are added only after the call.
    for inp, ws in bound.writes.items():
        for obj in given.get(inp, []):
            obj.expected |= ExpectedFields.declared(ws)
    return errors


def object_names(bound_to: object) -> list[str]:
    """The objects an input is bound to: one name, or the names of its members."""
    return [v for v in (bound_to.values() if isinstance(bound_to, Mapping) else [bound_to]) if isinstance(v, str)]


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
    if obj.value is not None:
        fits = want.holds(obj.value)
    else:  # whether a value of cls (a class or a union) may be an annotation; the step checks it when it runs
        cls = obj.type.cls
        members = cls.__args__ if isinstance(cls, UnionType) else (cls,)
        fits = cls == annotation or (
            isinstance(annotation, type) and any(isinstance(c, type) and issubclass(c, annotation) for c in members)
        )
    if not fits:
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
        out = ExpectedFields.from_value(t, files)
    for k in (
        earlier_targets.get(p, ExpectedFields(all_unknown=True)) for p in paths.paths if p not in existing
    ):  # a missing path is reported already
        out |= k
    return out
