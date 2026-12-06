"""Matching fields against prefixes, and showing them in messages."""

from __future__ import annotations

from collections.abc import Iterable

EVERY_MEMBER = object()  # in a CollectionHandler field: any member key


def within(f: tuple, prefix: tuple) -> bool:
    """Whether field ``f`` is ``prefix`` or under it; ``EVERY_MEMBER`` in ``prefix`` matches any member."""
    return len(f) >= len(prefix) and all(p is EVERY_MEMBER or p == k for p, k in zip(prefix, f, strict=False))


def under(f: tuple, prefixes: Iterable[tuple]) -> bool:
    """Whether ``f`` is one of ``prefixes`` or under one."""
    return any(within(f, p) for p in prefixes)


def missing(wanted: Iterable[tuple], have: Iterable[tuple]) -> list[tuple]:
    """The fields of ``wanted`` with none of ``have`` under them."""
    have = list(have)
    return [w for w in wanted if not any(within(h, w) for h in have)]


def outside(have: Iterable[tuple], declared: Iterable[tuple]) -> list[tuple]:
    """The fields of ``have`` under none of ``declared``."""
    declared = list(declared)
    return [h for h in have if not under(h, declared)]


def show(f: tuple) -> str:
    """``f`` as in messages: ``[obsm, pca]``."""
    return "[" + ", ".join("null" if k is None else "*" if k is EVERY_MEMBER else str(k) for k in f) + "]"
