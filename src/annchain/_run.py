"""Running one step: give it only its reads, check what it added and returned, keep only that."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from annchain._step import BoundStep
from annchain._types import OutputPath, RegisteredType, coerce_paths, is_paths, type_of
from annchain.fields import Field, SameFieldsAs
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


@dataclass(frozen=True)
class ExpectedFields:
    """The fields an object is expected to hold, as far as the planner can tell before anything runs.

    ``present`` are there. Under a prefix in ``unknown_under``, what is there is seen only when the plan runs, such as
    what a step reads of an object loaded by the plan; with ``all_unknown``, nothing is known of the object until then.
    The run checks with ``present`` alone: every field it has.
    """

    present: frozenset[Field] = frozenset()
    unknown_under: frozenset[Field] = frozenset()
    all_unknown: bool = False

    @classmethod
    def declared(cls, fields: Iterable[Field]) -> ExpectedFields:
        """What a step declares it adds: each field is there, and may be a prefix, whose fields are seen when it runs."""
        fields = frozenset(fields)
        return cls(fields, fields)

    def select(self, fields: Iterable[Field] | None) -> ExpectedFields:
        """What a handler's ``select(value, fields)`` would leave; ``None``: every field."""
        if fields is None:
            return self
        fields = list(fields)
        unknown = {f for f in fields if self.all_unknown or field_is_under_any(f, self.unknown_under)}
        return ExpectedFields(
            frozenset(f for f in self.present if field_is_under_any(f, fields)),
            frozenset(unknown | {u for u in self.unknown_under if field_is_under_any(u, fields)}),
        )

    def drop(self, fields: Iterable[Field]) -> ExpectedFields:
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


def input_problems(bound: BoundStep, inp: str, name: str, expected: ExpectedFields) -> list[str]:
    """What stops ``bound`` from taking an object holding ``expected`` as its input ``inp``; planner and run both ask.

    A read under or above a prefix of ``expected.unknown_under`` is left to the run.
    """
    reads, writes = bound.reads[inp], bound.writes.get(inp, ())
    have, unknown = expected.present, expected.unknown_under
    out = []
    if not expected.all_unknown and (
        lacking := [
            f
            for f in fields_not_provided(reads, have)
            if not field_is_under_any(f, unknown) and not any(field_is_under(u, f) for u in unknown)
        ]
    ):
        out.append(f"reads {list(map(format_field, lacking))} of {name!r}, which no input or earlier step provides")
    if clash := [format_field(w) for w in writes if any(field_is_under(h, w) or field_is_under(w, h) for h in have)]:
        out.append(f"would overwrite {clash} of {name!r}")
    return out


def fields_of(t: RegisteredType, value: Any) -> dict[Field, Any]:
    """``value``'s fields by its type ``t``; an opaque value has none."""
    return t.handler.fields(value) if t.handler is not None else {}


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
    name = lambda n, k: n if k is None else f"{n}[{k}]"
    problems: list[str] = []
    for n, members in each.items():
        t = type_of(s.inputs[n])
        for k, value in members.items():
            if not t.holds(value):
                raise TypeError(f"{bound.name}: input {name(n, k)!r} takes {t.name}, got {type(value).__name__}")
            problems += input_problems(bound, n, name(n, k), ExpectedFields(frozenset(fields_of(t, value))))
    if problems:
        raise ValueError(f"{bound.name}: {'; '.join(problems)}")
    given: dict[str, dict[Any, Any]] = {}
    before: dict[tuple[str, Any], dict[Field, Any]] = {}
    for n, members in each.items():
        handler = type_of(s.inputs[n]).handler
        given[n] = {k: v if handler is None else handler.select(v, bound.selected(n)) for k, v in members.items()}
        for k, g in given[n].items() if handler is not None else ():  # of files, their fields: select keeps every path
            have = handler.fields(g)  # type: ignore[union-attr]
            before[n, k] = have if n in bound.reads_whole else fields_under(have, bound.reads[n])

    result = s.fn(*(g if n in s.collections else g[None] for n, g in given.items()), **(bound.params | dict(targets)))

    added: dict[tuple[str, Any], dict[Field, Any]] = {}
    for (n, k), old in before.items():
        if is_paths(s.inputs[n]):  # files are not changed in place
            continue
        now = type_of(s.inputs[n]).handler.fields(given[n][k])  # type: ignore[union-attr]
        writes = bound.writes.get(n, ())
        if removed := sorted(map(format_field, old.keys() - now.keys())):
            raise ValueError(
                f"{bound.name} removed {removed} of {name(n, k)!r}, which it read; a step only adds fields"
            )
        extra = sorted(map(format_field, fields_under_none(now.keys() - old.keys(), writes)))
        absent = sorted(map(format_field, fields_not_provided(writes, now)))
        if extra or absent:
            raise ValueError(f"{bound.name}: wrote undeclared {extra}, did not write {absent} of {name(n, k)!r}")
        if replaced := sorted(format_field(f) for f in old if not _same(now[f], old[f])):
            raise ValueError(
                f"{bound.name} replaced {replaced} of {name(n, k)!r}, which it read; a step only adds fields"
            )
        added[n, k] = {f: now[f] for f in now.keys() - old.keys()}

    names = list(bound.outputs)
    if not names and result is not None:
        raise ValueError(f"{bound.name} returned a {type(result).__name__}; it declares no new outputs")
    new = {} if not names else {names[0]: result} if len(names) == 1 else dict(result or {})
    if set(new) != set(names):
        raise ValueError(f"{bound.name} returned the outputs {sorted(new)}; it declares {names}")
    for o, (cls, fields) in bound.outputs.items():
        t = type_of(cls)
        if o in s.output_collections:  # a dict, member -> value
            if not isinstance(new[o], Mapping) or not all(isinstance(k, str) and k for k in new[o]):
                raise TypeError(f"{bound.name}: output {o!r} is several objects, a dict by name; got {new[o]!r}")
            if len(new[o]) == 0:
                raise ValueError(f"{bound.name}: output {o!r} is several objects, and has none")
            if isinstance(fields, SameFieldsAs) and set(new[o]) != set(each[fields.name]):
                raise ValueError(
                    f"{bound.name}: output {o!r} has the members {sorted(new[o])}; "
                    f"{fields.name!r} has {sorted(map(str, each[fields.name]))}"
                )
            returned: list[tuple[str, Any, Any]] = [(f"{o}[{k}]", v, k) for k, v in new[o].items()]
        else:
            returned = [(o, new[o], None)]
        for label, value, k in returned:
            if not t.holds(value):
                raise TypeError(f"{bound.name}: output {label!r} is declared {t.name}, got {type(value).__name__}")
            have = fields_of(t, value)
            if t.handler is None:
                continue
            if isinstance(fields, SameFieldsAs):
                drop = bound.dropped(fields)
                want = {f for f in before[fields.name, k] if not field_is_under_any(f, drop)}
                undeclared, lacking = have.keys() - want, want - have.keys()
            elif fields is None:  # known once the step runs
                undeclared, lacking = set(), set()
            else:
                undeclared, lacking = set(fields_under_none(have, fields)), set(fields_not_provided(fields, have))
            if undeclared or lacking:
                raise ValueError(
                    f"{bound.name}: output {label!r} has {sorted(map(format_field, undeclared))} undeclared, "
                    f"lacks {sorted(map(format_field, lacking))}"
                )
    for (n, k), fields in added.items():
        for f, element in fields.items():
            type_of(s.inputs[n]).handler.put(each[n][k], f, element)  # type: ignore[union-attr]
    return new
