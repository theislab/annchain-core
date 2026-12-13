"""Fields: tuple paths into a value, such as ``("obsm", "pca")``.

A prefix holds every field under it. A type made of fields is
registered with a :class:`FieldHandler`, which parses, lists, selects and adds its fields, or with a
:class:`ReadOnlyFieldHandler`, which does not add them.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, Protocol, cast

__all__ = ["Field", "FieldHandler", "ReadOnlyFieldHandler", "same_fields_as"]

Field = tuple
"""A field: a tuple path into a value, such as ``("obsm", "pca")``."""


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

    No I/O: loading and writing are steps.
    """

    def parse(self, f: Any) -> Field:
        """A field from the type's notation, such as a JSON list."""

    def fields(self, value: Any) -> dict[Field, Any]:
        """Every field of ``value`` and its element, without loading data."""

    def select(self, value: Any, fields: Iterable[Field] | None) -> Any:
        """A new value holding only ``fields`` (prefixes included; ``None``: every field), its arrays shared but read-only."""


class FieldHandler(ReadOnlyFieldHandler, Protocol):
    """A :class:`ReadOnlyFieldHandler` that also adds fields, for a type steps write to."""

    def put(self, value: Any, field: Field, element: Any) -> None:
        """Add ``element`` to ``value`` as ``field``."""
