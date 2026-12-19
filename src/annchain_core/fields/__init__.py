"""Fields: the named parts of a value, held by the engine as tuple paths such as ``("obsm", "pca")``."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, Protocol, cast

__all__ = ["FieldHandler", "ReadOnlyFieldHandler", "SameFieldsAs"]


@dataclass(frozen=True)
class SameFieldsAs:
    """In a step's ``outputs``: a new output holding exactly the fields the step reads of input ``name``.

    Of the input's class; ``(cls, SameFieldsAs(name))`` for another, such as the fields a load reads of its files.
    ``drop`` names a list field parameter (not ``| None``): the fields it names, and those under them, are left out.
    """

    name: str
    drop: str | None = None


class ReadOnlyFieldHandler(Protocol):
    """What the engine needs of a type made of fields that no step changes, such as files.

    No I/O: loading and writing are steps. The engine holds fields as tuple paths. ``parse`` gives the type's field
    object, which a step gets for a field parameter. Where that object is not a tuple path, the handler also has:

    - ``field_types``, a tuple of the classes its field objects are, which a field parameter is annotated with;
    - ``path(field)``, the field object as a tuple path.

    The other methods take and give tuple paths.
    """

    def parse(self, field: Any) -> Any:
        """A field object from the type's notation, such as a JSON list, or from a Python value that names one."""

    def fields(self, value: Any) -> dict[tuple, Any]:
        """Every field of ``value`` and its element, without loading data."""

    def select(self, value: Any, fields: Iterable[tuple] | None) -> Any:
        """Select ``fields`` (prefixes included, ``None`` for all), preserving their values.

        Storage may be shared. For writable types, adding a field to the selection must leave the original
        unchanged. An optional ``project(value, fields)`` can build plan containers separately from step inputs
        under the same requirements.
        """


class FieldHandler(ReadOnlyFieldHandler, Protocol):
    """A :class:`ReadOnlyFieldHandler` that also adds fields, for a type steps write to."""

    def put(self, value: Any, field: tuple, element: Any) -> None:
        """Add ``element`` to ``value`` as ``field``."""
