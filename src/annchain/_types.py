"""Types and forms.

A *type* is a Python class. :func:`register_type` names one and, for a type made of fields, gives the
:class:`~annchain.fields.FieldHandler` that lists, selects and adds them, or a
:class:`~annchain.fields.ReadOnlyFieldHandler` that does not add them. Any other class is *opaque*: a step gets the value
whole. Fields are in :mod:`annchain.fields`.

A *form* is a namespaced ID with a predicate, such as ``annchain:scipy-csr``: how a field's element is held, checked on
the value without loading it. A step's ``check`` looks at the forms of what it reads and says those of what it writes.
"""

from __future__ import annotations

import functools
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from importlib.metadata import entry_points
from pathlib import Path
from types import UnionType
from typing import TYPE_CHECKING, Any

import numpy as np
from fast_array_utils import types as fau

if TYPE_CHECKING:
    from annchain.fields import ReadOnlyFieldHandler


@dataclass(frozen=True)
class RegisteredType:
    """A registered class, or an opaque one."""

    cls: Any
    name: str
    handler: ReadOnlyFieldHandler | None = None

    def holds(self, value: Any) -> bool:
        """Whether ``value`` is of this type: checked by its fields if they can, else with ``isinstance``."""
        if (holds := getattr(self.handler, "holds", None)) is not None:
            return holds(value)
        try:
            return isinstance(value, self.cls)
        except TypeError:  # an unregistered generic, such as list[int]: its container only
            return isinstance(value, self.cls.__origin__)


TYPES: dict[type, RegisteredType] = {}


@functools.cache
def load_entry_points(group: str) -> None:
    """Load every entry point of ``group``, once."""
    for ep in entry_points(group=group):
        ep.load()


def register_type(cls: Any, *, name: str, handler: ReadOnlyFieldHandler | None = None) -> Any:
    """Register class ``cls``, or a generic such as ``list[ad.AnnData]``, as type ``name``.

    ``handler`` for a type made of fields.
    """
    if ":" not in name:
        raise ValueError("use a namespaced type name, such as 'anndata:anndata'")
    if cls in TYPES:
        raise ValueError(f"{cls!r} is already registered as {TYPES[cls].name!r}")
    if other := [c for c, t in TYPES.items() if t.name == name]:
        raise ValueError(f"{name!r} already names {other[0]!r}")
    TYPES[cls] = RegisteredType(cls, name, handler)
    return cls


def type_of(annotation: Any) -> RegisteredType:
    """The registered type of a class (loading the ``annchain.types`` entry points once); else opaque."""
    annotation = object if annotation is Any else annotation
    if annotation not in TYPES:
        load_entry_points("annchain.types")
    if annotation in TYPES:
        return TYPES[annotation]
    for c in annotation.__mro__ if isinstance(annotation, type) else ():
        if c in TYPES:
            return TYPES[c]
    if isinstance(annotation, UnionType):
        return RegisteredType(annotation, " | ".join(a.__qualname__ for a in annotation.__args__))
    return RegisteredType(annotation, getattr(annotation, "__qualname__", repr(annotation)))


FORMS: dict[str, Callable[[Any], bool]] = {}


def register_form(name: str, predicate: Callable[[Any], bool]) -> str:
    """Register form ``name`` and its predicate, which must not load data."""
    if ":" not in name:
        raise ValueError("use a namespaced form ID, such as 'example:sorted-runs-v1'")
    if name in FORMS:
        raise ValueError(f"form {name!r} is already registered by {FORMS[name].__module__}")
    FORMS[name] = predicate
    return name


def forms_of(value: Any) -> tuple[str, ...]:
    """Every registered form ``value`` matches; with none, its type's name, which is no form ID (IDs have a ``:``)."""
    return tuple(name for name, m in FORMS.items() if m(value)) or (type(value).__name__,)


@dataclass(frozen=True)
class InputPaths:
    """Paths bound to a step input; the step opens them. One path, or several read as one (a base and its stores).

    A subclass registered with a field handler is a *path type*: its handler lists the fields the files hold from their
    metadata, so the planner checks what a load reads as it checks an in-memory value. A step input annotated with it
    takes plain ``InputPaths`` too, as a plan file gives them.
    """

    paths: tuple[Path, ...]

    def __init__(self, paths: str | Path | Iterable[str | Path]) -> None:
        paths = [paths] if isinstance(paths, str | Path) else paths
        object.__setattr__(self, "paths", tuple(Path(p) for p in paths))
        if len(self.paths) == 0:
            raise ValueError("InputPaths needs a path")

    @property
    def path(self) -> Path:
        """The one path."""
        if len(self.paths) != 1:
            raise ValueError(f"{self} has several paths")
        return self.paths[0]


def is_paths(cls: Any) -> bool:
    """Whether ``cls`` is :class:`InputPaths` or a path type."""
    return isinstance(cls, type) and issubclass(cls, InputPaths)


def coerce_paths(t: RegisteredType, value: Any) -> Any:
    """Plain :class:`InputPaths` given for path type ``t``, as ``t``; any other value as it is."""
    return t.cls(value.paths) if type(value) is InputPaths and is_paths(t.cls) else value


@dataclass(frozen=True)
class OutputPath:
    """Where a step writes.

    A step parameter annotated ``OutputPath`` takes a path that must not exist; the step writes there.
    ``overwrite`` is for the engine: what is there is removed just before the step runs, not before the plan, so the
    step always gets a path that does not exist (and ``overwrite`` false). In a plan file it is
    ``{path: ..., overwrite: true}``.
    """

    path: Path
    overwrite: bool = False


def _dask_blocks(value: Any, block_type: type | UnionType) -> bool:
    return isinstance(value, fau.DaskArray) and isinstance(value._meta, block_type)


register_form("annchain:numpy", lambda value: isinstance(value, np.ndarray))
register_form("annchain:scipy-csr", lambda value: isinstance(value, fau.csr_matrix | fau.csr_array))
register_form("annchain:scipy-csc", lambda value: isinstance(value, fau.csc_matrix | fau.csc_array))
register_form("annchain:dask-numpy", lambda value: _dask_blocks(value, np.ndarray))
register_form("annchain:dask-scipy-csr", lambda value: _dask_blocks(value, fau.csr_matrix | fau.csr_array))
register_form("annchain:dask-scipy-csc", lambda value: _dask_blocks(value, fau.csc_matrix | fau.csc_array))
register_form("annchain:zarr-array", lambda value: isinstance(value, fau.ZarrArray))
