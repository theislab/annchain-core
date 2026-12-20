"""Running one step: give it only its reads, validate its results and apply the returned writes."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from annchain_core._step import BoundStep
from annchain_core._types import OutputPath, RegisteredType, coerce_paths, is_paths, parse_path, type_of
from annchain_core.fields import ReadOnlyFieldHandler, SameFieldsAs
from annchain_core.fields.utils import (
    field_is_under,
    field_is_under_any,
    fields_not_provided,
    fields_under_none,
    format_field,
)


@dataclass(frozen=True)
class ExpectedFields:
    """The fields an object is expected to hold, as far as the planner can tell before anything runs.

    ``present`` are there. Under a prefix in ``unknown_under``, what is there is seen only when the plan runs, such as
    what a step reads of an object loaded by the plan; with ``all_unknown``, nothing is known of the object until then.
    The run checks with ``present`` alone: every field it has.
    """

    present: frozenset[tuple] = frozenset()
    unknown_under: frozenset[tuple] = frozenset()
    all_unknown: bool = False

    @classmethod
    def from_value(cls, t: RegisteredType, value: Any) -> ExpectedFields:
        """All field paths of an existing value. Opaque values have none."""
        return cls(frozenset(t.handler.fields(value))) if t.handler is not None else cls()

    @classmethod
    def declared(cls, fields: Iterable[tuple]) -> ExpectedFields:
        """What a step declares it adds: each field is there, and may be a prefix, whose fields are seen when it runs."""
        fields = frozenset(fields)
        return cls(fields, fields)

    def select(self, fields: Iterable[tuple] | None) -> ExpectedFields:
        """What a handler's ``select(value, fields)`` would leave; ``None``: every field."""
        if fields is None:
            return self
        fields = list(fields)
        unknown = {f for f in fields if self.all_unknown or field_is_under_any(f, self.unknown_under)}
        return ExpectedFields(
            frozenset(f for f in self.present if field_is_under_any(f, fields)),
            frozenset(unknown | {u for u in self.unknown_under if field_is_under_any(u, fields)}),
        )

    def drop(self, fields: Iterable[tuple]) -> ExpectedFields:
        """Without ``fields`` and the fields under them."""
        fields = list(fields)
        kept = lambda fs: frozenset(f for f in fs if not field_is_under_any(f, fields))
        return ExpectedFields(kept(self.present), kept(self.unknown_under), self.all_unknown)

    def __or__(self, other: ExpectedFields) -> ExpectedFields:
        return ExpectedFields(
            self.present | other.present,
            self.unknown_under | other.unknown_under,
            self.all_unknown or other.all_unknown,
        )


def lacking(fields: Iterable[tuple], expected: ExpectedFields) -> list[tuple]:
    """Which of ``fields`` an object holding ``expected`` lacks; one under or above an unknown prefix is left to the run."""
    if expected.all_unknown:
        return []
    unknown = expected.unknown_under
    return [
        f
        for f in fields_not_provided(tuple(fields), expected.present)
        if not field_is_under_any(f, unknown) and not any(field_is_under(u, f) for u in unknown)
    ]


def input_problems(bound: BoundStep, inp: str, name: str, expected: ExpectedFields) -> list[str]:
    """What stops ``bound`` from taking an object holding ``expected`` as its input ``inp``; planner and run both ask."""
    reads, writes = bound.reads[inp], bound.writes.get(inp, ())
    have = expected.present
    out = []
    if missing := lacking(reads, expected):
        out.append(f"reads {list(map(format_field, missing))} of {name!r}, which no input or earlier step provides")
    if clash := [format_field(w) for w in writes if any(field_is_under(h, w) or field_is_under(w, h) for h in have)]:
        out.append(f"would overwrite {clash} of {name!r}")
    return out


def _snapshot(handler: ReadOnlyFieldHandler, value: Any) -> dict[tuple, Any]:
    """Keep element references for a selected in-memory input only."""
    assert hasattr(handler, "get")  # checked at registration
    return {f: handler.get(value, f) for f in handler.fields(value)}


def _label(name: str, member: str | None) -> str:
    return name if member is None else f"{name}[{member}]"


def returned_writes(
    bound: BoundStep, returned: Any, each: Mapping[str, Mapping[Any, Any]]
) -> dict[tuple[str, Any], dict[tuple, Any]]:
    """The fields ``bound`` returned to write, per input and member, as exactly its declared writes.

    A step that writes to one input returns ``{key: value}``; one that writes to several, ``{input: {key: value}}``;
    for an input of several objects, ``{member: {key: value}}``. A key is a write parameter's name, such as
    ``"out"``, or a field in the type's notation, such as ``("ratio",)``.
    """
    s = bound.step
    writing = sorted(s.writes)
    if not writing:
        return {}
    if not isinstance(returned, Mapping):
        raise TypeError(f"{bound.name} writes fields; it returns them as a dict, got {type(returned).__name__}")
    per_input = {writing[0]: returned} if len(writing) == 1 else returned
    if set(per_input) != set(writing):
        raise ValueError(f"{bound.name} returned fields for {sorted(map(str, per_input))}; it writes to {writing}")
    out: dict[tuple[str, Any], dict[tuple, Any]] = {}
    for n in writing:
        handler = type_of(s.inputs[n]).handler
        assert handler is not None  # only fielded inputs can have writes
        per_member = per_input[n] if n in s.collections else {None: per_input[n]}
        if not isinstance(per_member, Mapping) or set(per_member) != set(each[n]):
            raise ValueError(f"{bound.name} writes to every member of {n!r}; it returns {{member: fields}} for each")
        for k, fields in per_member.items():
            if not isinstance(fields, Mapping):
                raise TypeError(
                    f"{bound.name} returns the fields of {_label(n, k)!r} as a dict, got {type(fields).__name__}"
                )
            paths: dict[tuple, Any] = {}
            for key, value in fields.items():
                if isinstance(key, str) and key in s.writes[n]:
                    if key in s.lists:
                        raise ValueError(f"{bound.name}: {key} is a list parameter; return each field separately")
                    if bound.field_paths[key] is None:
                        raise ValueError(f"{bound.name}: {key} is None and names no field")
                    path = bound.field_paths[key]
                else:
                    try:
                        path = parse_path(handler, key)
                    except Exception as e:  # a handler may raise any error for an invalid field
                        raise ValueError(f"{bound.name}: invalid returned field {key!r}: {e}") from e
                if path in paths:
                    raise ValueError(f"{bound.name} returned {format_field(path)} of {_label(n, k)!r} twice")
                paths[path] = value
            want = bound.writes[n]
            if extra := sorted(map(format_field, fields_under_none(paths.keys(), want))):
                raise ValueError(
                    f"{bound.name} returned {extra} for {_label(n, k)!r}, which it does not declare it writes"
                )
            if absent := sorted(map(format_field, fields_not_provided(want, paths))):
                raise ValueError(
                    f"{bound.name} did not return {absent} of {_label(n, k)!r}, which it declares it writes"
                )
            out[n, k] = paths
    return out


def call(bound: BoundStep, values: Mapping[str, Any], targets: Mapping[str, OutputPath]) -> dict[str, Any]:
    """Run ``bound`` on ``values`` (input -> value, a dict of members for an input of several), writing to ``targets``.

    Returns the new outputs.
    """
    s = bound.step
    # input -> member -> value; an input of one object is its one member, None
    each = {
        n: {
            k: coerce_paths(type_of(a), v)
            for k, v in (values[n].items() if n in s.collections else [(None, values[n])])
        }
        for n, a in s.inputs.items()
    }
    problems: list[str] = []
    sources = {fields.name for _, fields in bound.outputs.values() if isinstance(fields, SameFieldsAs)}
    selected: dict[str, frozenset[tuple]] = {}
    for n, members in each.items():
        t = type_of(s.inputs[n])
        for k, value in members.items():
            if not t.holds(value):
                raise TypeError(f"{bound.name}: input {_label(n, k)!r} takes {t.name}, got {type(value).__name__}")
            expected = ExpectedFields.from_value(t, value)
            problems += input_problems(bound, n, _label(n, k), expected)
            if n in sources:
                selected[n] = expected.select(bound.selected(n)).present
    if problems:
        raise ValueError(f"{bound.name}: {'; '.join(problems)}")
    given: dict[str, dict[Any, Any]] = {}
    before: dict[tuple[str, Any], dict[tuple, Any]] = {}
    for n, members in each.items():
        handler = type_of(s.inputs[n]).handler
        given[n] = {k: v if handler is None else handler.select(v, bound.selected(n)) for k, v in members.items()}
        if handler is not None and not is_paths(s.inputs[n]):
            for k, g in given[n].items():
                before[n, k] = _snapshot(handler, g)

    result = s.fn(*(g if n in s.collections else g[None] for n, g in given.items()), **(bound.params | dict(targets)))

    for (n, k), old in before.items():
        handler = type_of(s.inputs[n]).handler
        assert handler is not None
        now = _snapshot(handler, given[n][k])
        if removed := sorted(map(format_field, old.keys() - now.keys())):
            raise ValueError(
                f"{bound.name} removed {removed} of {_label(n, k)!r}, which it read; a step only adds fields"
            )
        if in_place := sorted(map(format_field, now.keys() - old.keys())):
            raise ValueError(
                f"{bound.name} added {in_place} to {_label(n, k)!r} in place; a step returns the fields it writes, "
                "and the engine adds them"
            )
        same = getattr(handler, "same_element", None)
        replaced = [
            format_field(f) for f, was in old.items() if now[f] is not was and (same is None or not same(was, now[f]))
        ]
        if replaced := sorted(replaced):
            raise ValueError(
                f"{bound.name} replaced {replaced} of {_label(n, k)!r}, which it read; a step only adds fields"
            )

    names = list(s.outputs)
    if s.writes and names:
        if not (isinstance(result, tuple) and len(result) == 2):
            raise TypeError(f"{bound.name} writes fields and makes new outputs; it returns (writes, outputs)")
        returned, result = result
    else:
        returned, result = (result, None) if s.writes else (None, result)
    added = returned_writes(bound, returned, each)

    if not names and result is not None:
        raise ValueError(f"{bound.name} returned a {type(result).__name__}; it declares no new outputs")
    new = {} if not names else {names[0]: result} if len(names) == 1 else dict(result or {})
    if set(new) != set(names):
        raise ValueError(f"{bound.name} returned the outputs {sorted(new)}; it declares {names}")
    for o, (cls, fields) in bound.outputs.items():
        value, t = new[o], type_of(cls)
        if not t.holds(value):
            raise TypeError(f"{bound.name}: output {o!r} is declared {t.name}, got {type(value).__name__}")
        if t.handler is not None and fields is not None:
            have = set(t.handler.fields(value))
            if isinstance(fields, SameFieldsAs):
                drop = bound.dropped(fields)
                want = {f for f in selected[fields.name] if not field_is_under_any(f, drop)}
                undeclared, missing = have - want, want - have
            else:
                undeclared, missing = set(fields_under_none(have, fields)), set(fields_not_provided(fields, have))
            if undeclared or missing:
                raise ValueError(
                    f"{bound.name}: output {o!r} has {sorted(map(format_field, undeclared))} undeclared, "
                    f"lacks {sorted(map(format_field, missing))}"
                )
    for (n, k), fields in added.items():
        for f, element in fields.items():
            type_of(s.inputs[n]).handler.put(each[n][k], f, element)  # type: ignore[union-attr]
    return new
