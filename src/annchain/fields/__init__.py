"""Fields: tuple paths into a value, such as ``("obsm", "pca")``.

A prefix holds every field under it; :data:`ALL_FIELDS`, the empty path, is the whole value. A type made of fields is
registered with a :class:`FieldHandler`, which parses, lists, selects and adds its fields, or with a
:class:`ReadOnlyFieldHandler`, which does not add them.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, Protocol, cast

from annchain._types import type_of
from annchain.fields.utils import EVERY_MEMBER, fields_not_provided, format_field

__all__ = ["ALL_FIELDS", "CollectionHandler", "Field", "FieldHandler", "ReadOnlyFieldHandler", "same_fields_as"]

Field = tuple
"""A field: a tuple path into a value, such as ``("obsm", "pca")``."""
ALL_FIELDS: Field = ()
"""The whole value, as the empty path. ``reads={"adata": [ALL_FIELDS]}`` reads all of it."""


@dataclass(frozen=True)
class same_fields_as:
    """In a step's ``outputs``: a new output holding exactly the fields the step reads of input ``name``.

    Of the input's class; ``(cls, same_fields_as(name))`` for another, such as the fields a load reads of its files.
    ``drop`` names a parameter annotated ``list[Field]``: the fields it names, and those under them, are left out.
    """

    name: str
    drop: str | None = None


class ReadOnlyFieldHandler(Protocol):
    """What the engine needs of a type made of fields that no step changes, such as files.

    No I/O: loading and writing are steps. A handler may also define ``holds(value)``, whether ``value`` is of its type,
    for a class ``isinstance`` cannot check, such as ``list[ad.AnnData]``; without it, the engine uses ``isinstance``.
    """

    def parse(self, f: Any) -> Field:
        """A field from the type's notation, such as a JSON list."""

    def fields(self, value: Any) -> dict[Field, Any]:
        """Every field of ``value`` and its element, without loading data."""

    def select(self, value: Any, fields: Iterable[Field]) -> Any:
        """A new value holding only ``fields`` (prefixes included), its arrays shared but read-only."""


class FieldHandler(ReadOnlyFieldHandler, Protocol):
    """A :class:`ReadOnlyFieldHandler` that also adds fields, for a type steps write to."""

    def put(self, value: Any, field: Field, element: Any) -> None:
        """Add ``element`` to ``value`` as ``field``."""


class CollectionHandler:
    """The fields of a list or dict of one fielded type, registered explicitly.

    ``register_type(list[ad.AnnData], name="anndata:list", handler=CollectionHandler(list, ad.AnnData))``. A field is
    the member (position or key) then the member's field. A field declared on the collection, such as ``[obsm, pca]``,
    is that field of every member: ``(EVERY_MEMBER, "obsm", "pca")``.
    """

    def __init__(self, container: type, member: type) -> None:
        self.container, self.member = container, member

    @property
    def _handler(self) -> ReadOnlyFieldHandler:
        if (handler := type_of(self.member).handler) is None:
            raise TypeError(f"{self.member.__qualname__} has no registered fields")
        return handler

    def _items(self, value: Any) -> Iterable[tuple[Any, Any]]:
        return value.items() if isinstance(value, dict) else enumerate(value)

    def holds(self, value: Any) -> bool:
        """A container of members."""
        return isinstance(value, self.container) and all(isinstance(v, self.member) for _, v in self._items(value))

    def parse(self, f: Any) -> Field:
        """The field of every member."""
        return (EVERY_MEMBER, *self._handler.parse(f))

    def fields(self, value: Any) -> dict[Field, Any]:
        """Each member's fields, under its position or key."""
        return {(m, *f): el for m, v in self._items(value) for f, el in self._handler.fields(v).items()}

    def select(self, value: Any, fields: Iterable[Field]) -> Any:
        """Each member with its fields among ``fields``; a missing field names the member."""
        fields = list(fields)
        out = {}
        for m, v in self._items(value):
            mine = [f[1:] for f in fields if len(f) == 0 or f[0] is EVERY_MEMBER or f[0] == m]
            have = self._handler.fields(v)
            if lacking := [format_field(f) for f in fields_not_provided(mine, have) if f]:
                raise KeyError(f"[{m}] has no {lacking}")
            out[m] = self._handler.select(v, mine)
        return out if isinstance(value, dict) else [out[i] for i in range(len(value))]

    def put(self, value: Any, field: Field, element: Any) -> None:
        """Add ``element`` to the member ``field`` starts with."""
        cast("FieldHandler", self._handler).put(value[field[0]], field[1:], element)
