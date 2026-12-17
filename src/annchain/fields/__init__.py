"""Fields: the named parts of a value, held by the engine as tuple paths such as ``("obsm", "pca")``.

A prefix holds every field under it. A type made of fields is
registered with a :class:`FieldHandler`, which parses, lists, selects and adds its fields, or with a
:class:`ReadOnlyFieldHandler`, which does not add them.
"""

from __future__ import annotations

import warnings
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, Protocol, cast

from annchain._types import Field as _Field

__all__ = ["FieldHandler", "ReadOnlyFieldHandler", "SameFieldsAs"]


def __getattr__(name: str) -> Any:
    if name == "Field":
        msg = (
            "annchain.fields.Field is deprecated: annotate a field parameter with its type's field classes, "
            "or tuple for a type whose fields are tuple paths"
        )
        warnings.warn(msg, FutureWarning, stacklevel=2)
        return _Field
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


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

    def parse(self, f: Any) -> Any:
        """A field object from the type's notation, such as a JSON list, or from a Python value that names one."""

    def fields(self, value: Any) -> dict[_Field, Any]:
        """Every field of ``value`` and its element, without loading data."""

    def select(self, value: Any, fields: Iterable[_Field] | None) -> Any:
        """A new value holding only ``fields`` (prefixes included; ``None``: every field), its arrays shared but read-only."""


class FieldHandler(ReadOnlyFieldHandler, Protocol):
    """A :class:`ReadOnlyFieldHandler` that also adds fields, for a type steps write to."""

    def put(self, value: Any, field: _Field, element: Any) -> None:
        """Add ``element`` to ``value`` as ``field``."""
