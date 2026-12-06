"""Fields: tuple paths into a value, such as ``("obsm", "pca")``.

A prefix holds every field under it; :data:`ALL_FIELDS`, the empty path, is the whole value. A type made of fields is
registered with a :class:`FieldAccess`, which parses, lists, selects and adds its fields.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any, Protocol

from annchain.types import type_of

Field = tuple
ALL_FIELDS: Field = ()
"""The empty path: the whole value. ``reads={"adata": [ALL_FIELDS]}`` reads all of it."""
EVERY_MEMBER = object()  # private to Collection: matches any member key in within()


def within(f: Field, prefix: Field) -> bool:
    """Whether field ``f`` is ``prefix`` or under it; :data:`EVERY_MEMBER` in ``prefix`` matches any member."""
    return len(f) >= len(prefix) and all(p is EVERY_MEMBER or p == k for p, k in zip(prefix, f, strict=False))


def under(f: Field, prefixes: Iterable[Field]) -> bool:
    """Whether ``f`` is one of ``prefixes`` or under one."""
    return any(within(f, p) for p in prefixes)


def missing(wanted: Iterable[Field], have: Iterable[Field]) -> list[Field]:
    """The fields of ``wanted`` with none of ``have`` under them."""
    have = list(have)
    return [w for w in wanted if not any(within(h, w) for h in have)]


def outside(have: Iterable[Field], declared: Iterable[Field]) -> list[Field]:
    """The fields of ``have`` under none of ``declared``."""
    declared = list(declared)
    return [h for h in have if not under(h, declared)]


def show(f: Field) -> str:
    """``f`` as in messages: ``[obsm, pca]``."""
    return "[" + ", ".join("null" if k is None else "*" if k is EVERY_MEMBER else str(k) for k in f) + "]"


class FieldAccess(Protocol):
    """What the engine needs of a type made of fields. No I/O: loading and writing are steps."""

    def parse(self, f: Any) -> Field:
        """A field from the type's notation, such as a JSON list."""

    def fields(self, value: Any) -> dict[Field, Any]:
        """Every field of ``value`` and its element, without loading data."""

    def select(self, value: Any, fields: Iterable[Field]) -> Any:
        """A new value holding only ``fields`` (prefixes included), its arrays shared but read-only."""

    def put(self, value: Any, field: Field, element: Any) -> None:
        """Add ``element`` to ``value`` as ``field``."""


class Collection:
    """The fields of a list or dict of one fielded type, registered explicitly.

    ``register_type(list[ad.AnnData], name="anndata:list", access=Collection(list, ad.AnnData))``. A field is the
    member (position or key) then the member's field. A field declared on the collection, such as ``[obsm, pca]``, is
    that field of every member: ``(EVERY_MEMBER, "obsm", "pca")``.
    """

    def __init__(self, container: type, member: type) -> None:
        self.container, self.member = container, member

    @property
    def _access(self) -> FieldAccess:
        if (access := type_of(self.member).access) is None:
            raise TypeError(f"{self.member.__qualname__} has no registered fields")
        return access

    def _items(self, value: Any) -> Iterable[tuple[Any, Any]]:
        return value.items() if isinstance(value, dict) else enumerate(value)

    def holds(self, value: Any) -> bool:
        """A container of members."""
        return isinstance(value, self.container) and all(isinstance(v, self.member) for _, v in self._items(value))

    def parse(self, f: Any) -> Field:
        """The field of every member."""
        return (EVERY_MEMBER, *self._access.parse(f))

    def fields(self, value: Any) -> dict[Field, Any]:
        """Each member's fields, under its position or key."""
        return {(m, *f): el for m, v in self._items(value) for f, el in self._access.fields(v).items()}

    def select(self, value: Any, fields: Iterable[Field]) -> Any:
        """Each member with its fields among ``fields``; a missing field names the member."""
        fields = list(fields)
        out = {}
        for m, v in self._items(value):
            mine = [f[1:] for f in fields if len(f) == 0 or f[0] is EVERY_MEMBER or f[0] == m]
            have = self._access.fields(v)
            if lacking := [show(f) for f in missing(mine, have) if f]:
                raise KeyError(f"[{m}] has no {lacking}")
            out[m] = self._access.select(v, mine)
        return out if isinstance(value, dict) else [out[i] for i in range(len(value))]

    def put(self, value: Any, field: Field, element: Any) -> None:
        """Add ``element`` to the member ``field`` starts with."""
        self._access.put(value[field[0]], field[1:], element)
