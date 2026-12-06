"""Running one step: give it only its reads, check what it added and returned, keep only that."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from annchain._step import Declaration, same_as
from annchain.types import ALL, Field, Target, matches, show, type_of, within


def _same(a: Any, b: Any) -> bool:
    return a is b or (type(a) is type(b) and callable(getattr(a, "equals", None)) and bool(a.equals(b)))


def _form_problems(port: str, have: Mapping[Field, Any], forms: Mapping[Field, tuple[str, ...]]) -> list[str]:
    return [
        f"{port}{show(f) if f else ''} is {type(el).__name__}, expected {ids}"
        for sel, ids in forms.items()
        for f, el in have.items()
        if within(f, sel) and not matches(el, ids)
    ]


def call(decl: Declaration, values: Mapping[str, Any], targets: Mapping[str, Target]) -> dict[str, Any]:
    """Run ``decl`` on ``values`` (input -> value), writing to ``targets``; returns the new outputs."""
    s = decl.step
    given: dict[str, Any] = {}
    before: dict[str, dict[Field, Any]] = {}
    problems: list[str] = []
    for n, annotation in s.inputs.items():
        value, t = values[n], type_of(annotation)
        if not isinstance(value, annotation):
            raise TypeError(f"{decl.label}: input {n!r} is a {t.name}, got {type(value).__name__}")
        if t.fields is None:
            problems += _form_problems(n, {ALL: value}, decl.accepts.get(n, {}))
            given[n] = value
            continue
        have = t.fields.fields(value)
        if missing := [show(f) for f in decl.reads[n] if f != ALL and not any(within(h, f) for h in have)]:
            raise KeyError(f"{decl.label}: input {n!r} lacks {missing}")
        if clash := [show(w) for w in decl.writes.get(n, ()) if any(within(h, w) or within(w, h) for h in have)]:
            raise ValueError(f"{decl.label} would overwrite {clash} of input {n!r}")
        problems += _form_problems(n, have, decl.accepts.get(n, {}))
        given[n] = t.fields.select(value, decl.reads[n])
        before[n] = t.fields.fields(given[n])
    if problems:
        raise TypeError(f"{decl.label}: {'; '.join(problems)}")

    result = decl.impl.fn(*given.values(), **(decl.params | dict(targets)))

    added: dict[str, dict[Field, Any]] = {}
    for n, old in before.items():
        now = type_of(s.inputs[n]).fields.fields(given[n])  # type: ignore[union-attr]
        writes = decl.writes.get(n, ())
        if removed := sorted(map(show, old.keys() - now.keys())):
            raise ValueError(f"{decl.label} removed {removed} of {n!r}, which it read; a step only adds fields")
        extra = sorted(show(f) for f in now.keys() - old.keys() if not any(within(f, w) for w in writes))
        absent = sorted(show(w) for w in writes if not any(within(f, w) for f in now))
        if extra or absent:
            raise ValueError(f"{decl.label}: wrote undeclared {extra}, did not write {absent}")
        if replaced := sorted(show(f) for f in old if not _same(now[f], old[f])):
            raise ValueError(f"{decl.label} replaced {replaced} of {n!r}, which it read; a step only adds fields")
        added[n] = {f: now[f] for f in now.keys() - old.keys()}
        problems += _form_problems(n, added[n], decl.produces.get(n, {}))

    names = list(decl.new)
    if not names and result is not None:
        raise ValueError(f"{decl.label} returned a {type(result).__name__}; it declares no new outputs")
    new = {} if not names else {names[0]: result} if len(names) == 1 else dict(result or {})
    if set(new) != set(names):
        raise ValueError(f"{decl.label} returned the outputs {sorted(new)}; it declares {names}")
    for o, (cls, fields) in decl.new.items():
        value, t = new[o], type_of(cls)
        if not isinstance(value, cls):
            raise TypeError(f"{decl.label}: output {o!r} is a {t.name}, got {type(value).__name__}")
        if t.fields is None:
            problems += _form_problems(o, {ALL: value}, decl.produces.get(o, {}))
            continue
        have = t.fields.fields(value)
        if isinstance(fields, same_as):
            want = type_of(s.inputs[fields.name]).fields.fields(values[fields.name]).keys()  # type: ignore[union-attr]
            undeclared, lacking = have.keys() - want, want - have.keys()
        elif ALL in fields:
            undeclared, lacking = set(), set()
        else:
            undeclared = {h for h in have if not any(within(h, f) for f in fields)}
            lacking = {f for f in fields if not any(within(h, f) for h in have)}
        if undeclared or lacking:
            raise ValueError(
                f"{decl.label}: output {o!r} has {sorted(map(show, undeclared))} undeclared, "
                f"lacks {sorted(map(show, lacking))}"
            )
        problems += _form_problems(o, have, decl.produces.get(o, {}))
    if problems:
        raise TypeError(f"{decl.label}: {'; '.join(problems)}")
    for n, fields in added.items():
        for f, element in fields.items():
            type_of(s.inputs[n]).fields.put(values[n], f, element)  # type: ignore[union-attr]
    return new
