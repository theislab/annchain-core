"""Running one step: give it only its reads, check what it added and returned, keep only that."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

from annchain._step import BoundStep
from annchain._types import OutputPath, RegisteredType, coerce_paths, forms_of, is_paths, type_of
from annchain.fields import ALL_FIELDS, Field, same_fields_as
from annchain.fields.utils import (
    field_is_under,
    field_is_under_any,
    fields_not_provided,
    fields_under,
    fields_under_none,
    format_field,
)


def _same(a: Any, b: Any) -> bool:
    return a is b or (type(a) is type(b) and callable(getattr(a, "equals", None)) and bool(a.equals(b)))


Forms = Mapping[Field, tuple[str, ...] | None]
"""Field -> the forms it has; ``None`` while unknown."""


def _form_problems(port: str, have: Forms, expected: Mapping[Field, tuple[str, ...]]) -> list[str]:
    return [
        f"{port}{format_field(f) if f else ''} is {', '.join(forms)}, expected {ids}"
        for sel, ids in expected.items()
        for f, forms in have.items()
        if field_is_under(f, sel) and forms is not None and not set(forms) & set(ids)
    ]


def input_problems(bound: BoundStep, inp: str, name: str, have: Forms, unlisted: Iterable[Field] = ()) -> list[str]:
    """What stops ``bound`` from taking ``have`` as its input ``inp``; the planner and the run both check this.

    The planner passes ``unlisted``, prefixes whose fields are not known yet: a read under one, or above one, is checked
    when the step runs.
    """
    reads, writes = bound.reads[inp], bound.writes.get(inp, ())
    unlisted = list(unlisted)
    out = []
    if lacking := [
        f
        for f in fields_not_provided([f for f in reads if f != ALL_FIELDS], have)
        if not field_is_under_any(f, unlisted) and not any(field_is_under(u, f) for u in unlisted)
    ]:
        out.append(f"reads {list(map(format_field, lacking))} of {name!r}, which no input or earlier step provides")
    if clash := [
        format_field(w) for w in writes if any(field_is_under(h, w) or (h and field_is_under(w, h)) for h in have)
    ]:
        out.append(f"would overwrite {clash} of {name!r}")
    return out + _form_problems(f"input {inp!r}: {name!r}", fields_under(have, reads), bound.accepts.get(inp, {}))


def fields_of(t: RegisteredType, value: Any) -> dict[Field, Any]:
    """``value``'s fields by its type ``t``; an opaque value is one field, the whole of it."""
    return t.handler.fields(value) if t.handler is not None else {ALL_FIELDS: value}


def forms_by_field(fields: Mapping[Field, Any]) -> dict[Field, tuple[str, ...] | None]:
    return {f: forms_of(el) for f, el in fields.items()}


def call(bound: BoundStep, values: Mapping[str, Any], targets: Mapping[str, OutputPath]) -> dict[str, Any]:
    """Run ``bound`` on ``values`` (input -> value), writing to ``targets``; returns the new outputs."""
    s = bound.step
    values = {n: coerce_paths(type_of(a), values[n]) for n, a in s.inputs.items()}
    given: dict[str, Any] = {}
    before: dict[str, dict[Field, Any]] = {}
    problems: list[str] = []
    forms: dict[str, Mapping[Field, Any]] = {}  # of a path input, its elements
    for n, annotation in s.inputs.items():
        value, t = values[n], type_of(annotation)
        if not t.holds(value):
            raise TypeError(f"{bound.label}: input {n!r} takes {t.name}, got {type(value).__name__}")
        fields = fields_of(t, value)
        files = is_paths(t.cls)  # have no forms: the implementation is told how they hold each field
        forms[n] = fields if files else forms_by_field(fields)
        problems += input_problems(bound, n, n, dict.fromkeys(fields) if files else forms[n])
    if problems:
        raise ValueError(f"{bound.label}: {'; '.join(problems)}")
    bound = bound.with_input_forms(forms)
    for n, annotation in s.inputs.items():
        value, handler = values[n], type_of(annotation).handler
        given[n] = value if handler is None else handler.select(value, bound.reads[n])
        if handler is not None:  # of files, their fields: a path type's select keeps every path
            before[n] = fields_under(handler.fields(given[n]), bound.reads[n])

    result = bound.impl.fn(*given.values(), **(bound.params | dict(targets)))

    added: dict[str, dict[Field, Any]] = {}
    for n, old in before.items():
        if is_paths(s.inputs[n]):  # files are not changed in place
            continue
        now = type_of(s.inputs[n]).handler.fields(given[n])  # type: ignore[union-attr]
        writes = bound.writes.get(n, ())
        if removed := sorted(map(format_field, old.keys() - now.keys())):
            raise ValueError(f"{bound.label} removed {removed} of {n!r}, which it read; a step only adds fields")
        extra = sorted(map(format_field, fields_under_none(now.keys() - old.keys(), writes)))
        absent = sorted(map(format_field, fields_not_provided(writes, now)))
        if extra or absent:
            raise ValueError(f"{bound.label}: wrote undeclared {extra}, did not write {absent}")
        if replaced := sorted(format_field(f) for f in old if not _same(now[f], old[f])):
            raise ValueError(f"{bound.label} replaced {replaced} of {n!r}, which it read; a step only adds fields")
        added[n] = {f: now[f] for f in now.keys() - old.keys()}
        problems += _form_problems(n, forms_by_field(added[n]), bound.produces.get(n, {}))

    names = list(bound.outputs)
    if not names and result is not None:
        raise ValueError(f"{bound.label} returned a {type(result).__name__}; it declares no new outputs")
    new = {} if not names else {names[0]: result} if len(names) == 1 else dict(result or {})
    if set(new) != set(names):
        raise ValueError(f"{bound.label} returned the outputs {sorted(new)}; it declares {names}")
    for o, (cls, fields) in bound.outputs.items():
        value, t = new[o], type_of(cls)
        if not t.holds(value):
            raise TypeError(f"{bound.label}: output {o!r} is declared {t.name}, got {type(value).__name__}")
        have = fields_of(t, value)
        if t.handler is not None:
            if isinstance(fields, same_fields_as):
                want = before[fields.name].keys()
                undeclared, lacking = have.keys() - want, want - have.keys()
            elif ALL_FIELDS in fields:
                undeclared, lacking = set(), set()
            else:
                undeclared, lacking = set(fields_under_none(have, fields)), set(fields_not_provided(fields, have))
            if undeclared or lacking:
                raise ValueError(
                    f"{bound.label}: output {o!r} has {sorted(map(format_field, undeclared))} undeclared, "
                    f"lacks {sorted(map(format_field, lacking))}"
                )
        problems += _form_problems(o, forms_by_field(have), bound.produces.get(o, {}))
    if problems:
        raise TypeError(f"{bound.label}: {'; '.join(problems)}")
    for n, fields in added.items():
        for f, element in fields.items():
            type_of(s.inputs[n]).handler.put(values[n], f, element)  # type: ignore[union-attr]
    return new
