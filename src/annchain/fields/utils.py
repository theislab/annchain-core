"""Helpers for field handlers: matching fields against prefixes, and formatting them for messages.

A prefix stands for itself and every field under it: ``[obsm]`` covers ``[obsm, pca]``.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

__all__ = ["field_is_under", "field_is_under_any", "fields_under_none", "format_field"]

EVERY_MEMBER = object()  # in a CollectionHandler field: any member key


def field_is_under(f: tuple, prefix: tuple) -> bool:
    """Whether field ``f`` is ``prefix`` or under it.

    In a collection's field declared for every member, printed ``*``, that key matches any member; a member named
    ``"*"`` is only itself.
    """
    return len(f) >= len(prefix) and all(p is EVERY_MEMBER or p == k for p, k in zip(prefix, f, strict=False))


def field_is_under_any(f: tuple, prefixes: Iterable[tuple]) -> bool:
    """Whether field ``f`` is under one of ``prefixes``."""
    return any(field_is_under(f, p) for p in prefixes)


def fields_under(have: Mapping[tuple, Any], prefixes: Iterable[tuple]) -> dict[tuple, Any]:
    """The items of ``have`` whose field is under one of ``prefixes``."""
    prefixes = list(prefixes)
    return {f: v for f, v in have.items() if field_is_under_any(f, prefixes)}


def fields_not_provided(wanted: Iterable[tuple], have: Iterable[tuple]) -> list[tuple]:
    """The fields of ``wanted`` with none of ``have`` under them.

    ``[*, f]`` must be on every member; it is reported as ``[m, f]`` for each member ``m`` that lacks it.
    """
    have = list(have)
    return [m for w in wanted for m in _lacking(w, have)]


def _lacking(w: tuple, have: list[tuple]) -> list[tuple]:
    if EVERY_MEMBER not in w:
        return [] if any(field_is_under(h, w) for h in have) else [w]
    i = w.index(EVERY_MEMBER)
    if any(field_is_under(h, w) and h[i] is EVERY_MEMBER for h in have):
        return []
    members = dict.fromkeys(
        h[i] for h in have if len(h) > i and h[i] is not EVERY_MEMBER and field_is_under(h[:i], w[:i])
    )
    if not members:
        return [w]
    return [f for m in members for f in _lacking((*w[:i], m, *w[i + 1 :]), have)]


def fields_under_none(have: Iterable[tuple], declared: Iterable[tuple]) -> list[tuple]:
    """The fields of ``have`` under none of ``declared``."""
    declared = list(declared)
    return [h for h in have if not field_is_under_any(h, declared)]


def format_field(f: tuple) -> str:
    """``f`` as in messages: ``[obsm, pca]``."""
    return "[" + ", ".join("null" if k is None else "*" if k is EVERY_MEMBER else str(k) for k in f) + "]"
