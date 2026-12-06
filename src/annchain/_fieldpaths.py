"""Matching fields against prefixes, and showing them in messages."""

from __future__ import annotations

from collections.abc import Iterable

EVERY_MEMBER = object()  # in a CollectionHandler field: any member key


def within(f: tuple, prefix: tuple) -> bool:
    """Whether field ``f`` is ``prefix`` or under it; ``EVERY_MEMBER`` in ``prefix`` matches any member."""
    return len(f) >= len(prefix) and all(p is EVERY_MEMBER or p == k for p, k in zip(prefix, f, strict=False))


def under(f: tuple, prefixes: Iterable[tuple]) -> bool:
    return any(within(f, p) for p in prefixes)


def missing(wanted: Iterable[tuple], have: Iterable[tuple]) -> list[tuple]:
    """The fields of ``wanted`` with none of ``have`` under them; ``[*, f]`` lacking is ``[m, f]`` per member ``m``."""
    have = list(have)
    return [m for w in wanted for m in _lacking(w, have)]


def _lacking(w: tuple, have: list[tuple]) -> list[tuple]:
    if EVERY_MEMBER not in w:
        return [] if any(within(h, w) for h in have) else [w]
    i = w.index(EVERY_MEMBER)
    if any(within(h, w) and h[i] is EVERY_MEMBER for h in have):
        return []
    members = dict.fromkeys(h[i] for h in have if len(h) > i and h[i] is not EVERY_MEMBER and within(h[:i], w[:i]))
    if not members:
        return [w]
    return [f for m in members for f in _lacking((*w[:i], m, *w[i + 1 :]), have)]


def outside(have: Iterable[tuple], declared: Iterable[tuple]) -> list[tuple]:
    """The fields of ``have`` under none of ``declared``."""
    declared = list(declared)
    return [h for h in have if not under(h, declared)]


def show(f: tuple) -> str:
    """``f`` as in messages: ``[obsm, pca]``."""
    return "[" + ", ".join("null" if k is None else "*" if k is EVERY_MEMBER else str(k) for k in f) + "]"
