"""Helpers for field handlers: matching fields against prefixes, and formatting them for messages.

A prefix stands for itself and every field under it: ``[obsm]`` covers ``[obsm, pca]``.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

__all__ = ["field_is_under", "field_is_under_any", "fields_under_none", "format_field"]


def field_is_under(f: tuple, prefix: tuple) -> bool:
    """Whether field ``f`` is ``prefix`` or under it."""
    return f[: len(prefix)] == prefix


def field_is_under_any(f: tuple, prefixes: Iterable[tuple]) -> bool:
    """Whether field ``f`` is under one of ``prefixes``."""
    return any(field_is_under(f, p) for p in prefixes)


def fields_under(have: Mapping[tuple, Any], prefixes: Iterable[tuple]) -> dict[tuple, Any]:
    """The items of ``have`` whose field is under one of ``prefixes``."""
    prefixes = list(prefixes)
    return {f: v for f, v in have.items() if field_is_under_any(f, prefixes)}


def fields_not_provided(wanted: Iterable[tuple], have: Iterable[tuple]) -> list[tuple]:
    """The fields of ``wanted`` with none of ``have`` under them."""
    have = list(have)
    return [w for w in wanted if not any(field_is_under(h, w) for h in have)]


def fields_under_none(have: Iterable[tuple], declared: Iterable[tuple]) -> list[tuple]:
    """The fields of ``have`` under none of ``declared``."""
    declared = list(declared)
    return [h for h in have if not field_is_under_any(h, declared)]


def format_field(f: tuple) -> str:
    """``f`` as in messages: ``[obsm, pca]``."""
    return "[" + ", ".join("null" if k is None else str(k) for k in f) + "]"
