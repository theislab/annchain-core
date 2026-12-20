"""Fields: the named parts of a value, held by the engine as tuple paths such as ``("ratio",)``."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Protocol

__all__ = ["FieldHandler", "ReadOnlyFieldHandler", "SameFieldsAs"]


@dataclass(frozen=True)
class SameFieldsAs:
    """In a step's ``outputs``: a new output holding exactly the fields the step reads of input ``name``.

    Of the input's class; ``(cls, SameFieldsAs(name))`` for another, such as the fields a load reads of its files.
    ``drop`` names a list field parameter (not ``| None``): the fields it names, and those under them, are left out.
    """

    name: str
    drop: str | None = None


class ReadOnlyFieldHandler[Value, Field](Protocol):
    """Handler for a type without declared field writes, such as files.

    Handlers may inspect metadata. Steps load and write data. The engine holds fields as tuple paths.
    ``parse`` gives the type's field object, which a step gets for a field parameter. Where that object
    is not a tuple path, the handler also has:

    - ``field_types``, a tuple of the classes its field objects are, which a field parameter is annotated with;
    - ``path(field)``, the field object as a tuple path.

    ``Value`` is the container type and ``Field`` is the result of parsing a field reference.
    A read-only handler has no ``put``. It still supplies private in-memory selections.
    """

    def parse(self, field: object, /) -> Field:
        """A field object from the type's notation, such as a JSON list, or from a Python value that names one."""

    def fields(self, value: Value, /) -> Iterable[tuple]:
        """List the field paths without fetching elements."""

    def select(self, value: Value, fields: Iterable[tuple] | None, /) -> Value:
        """Select ``fields`` (prefixes included, ``None`` for all), preserving their values.

        Return a fresh in-memory container whose fields can be added, removed or rebound
        independently. The elements remain borrowed and may share storage. A path handler
        returns the paths. Optional ``project(value, fields)`` builds private plan containers
        and results under the same isolation rule.
        """


class FieldHandler[Value, Field, Element](ReadOnlyFieldHandler[Value, Field], Protocol):
    """A :class:`ReadOnlyFieldHandler` that also adds fields, for a type steps write to."""

    def put(self, value: Value, field: tuple, element: Element, /) -> None:
        """Add ``element`` to ``value`` as ``field``."""
