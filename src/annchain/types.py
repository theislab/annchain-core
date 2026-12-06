"""Types, fields and forms.

A *type* is a Python class. :func:`register_type` names one and, for a type made of fields, gives the :class:`Fields`
that lists, selects and adds them. Any other class is *opaque*: a step gets the value whole.

A *field* is a tuple path, such as ``("obsm", "pca")``. A prefix holds every field under it; ``ALL``, the empty path,
is the whole value.

A *form* is a namespaced ID with a predicate, such as ``annchain:scipy-csr``: what an implementation accepts and
produces for a field, checked on the value without loading it.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from importlib.metadata import entry_points
from pathlib import Path
from types import UnionType
from typing import Any, Protocol

import numpy as np
from fast_array_utils import types as fau

Field = tuple
ALL: Field = ()
"""The empty path: the whole value. ``reads={"adata": [ALL]}`` reads all of it."""
ANY = "*"
"""``accepts=ANY`` / ``produces=ANY``: an implementation that takes or makes any form."""


def within(f: Field, prefix: Field) -> bool:
    """Whether field ``f`` is ``prefix`` or under it."""
    return f[: len(prefix)] == prefix


def show(f: Field) -> str:
    """``f`` as in messages: ``[obsm, pca]``."""
    return "[" + ", ".join("null" if k is None else str(k) for k in f) + "]"


class Fields(Protocol):
    """What the engine needs of a type made of fields. No I/O: loading and writing are steps."""

    def parse(self, f: Any) -> Field:
        """A field from the type's notation, such as a JSON list."""

    def fields(self, value: Any) -> dict[Field, Any]:
        """Every field of ``value`` and its element, without loading data."""

    def select(self, value: Any, fields: Iterable[Field]) -> Any:
        """A new value holding only ``fields`` (prefixes included), its arrays shared but read-only."""

    def put(self, value: Any, field: Field, element: Any) -> None:
        """Add ``element`` to ``value`` as ``field``."""


@dataclass(frozen=True)
class Type:
    """A registered class, or an opaque one."""

    cls: Any
    name: str
    fields: Fields | None = None


TYPES: dict[type, Type] = {}
_loaded = False


def register_type(cls: type, *, name: str, fields: Fields | None = None) -> type:
    """Register class ``cls`` as type ``name``; ``fields`` for a type made of fields."""
    if ":" not in name:
        raise ValueError("use a namespaced type name, such as 'anndata:anndata'")
    if cls in TYPES and TYPES[cls].name != name:
        raise ValueError(f"{cls.__qualname__} is already registered as {TYPES[cls].name!r}")
    TYPES[cls] = Type(cls, name, fields)
    return cls


def type_of(annotation: Any) -> Type:
    """The registered type of a class (loading the ``annchain.types`` entry points once); else opaque."""
    global _loaded
    if isinstance(annotation, type) and annotation not in TYPES and not _loaded:
        _loaded = True
        for ep in entry_points(group="annchain.types"):
            ep.load()
    for c in annotation.__mro__ if isinstance(annotation, type) else ():
        if c in TYPES:
            return TYPES[c]
    if isinstance(annotation, UnionType):
        return Type(annotation, " | ".join(a.__qualname__ for a in annotation.__args__))
    return Type(annotation, getattr(annotation, "__qualname__", repr(annotation)))


FORMS: dict[str, Callable[[Any], bool]] = {}


def register_form(name: str, matches: Callable[[Any], bool]) -> str:
    """Register form ``name`` and its predicate, which must not load data."""
    if ":" not in name:
        raise ValueError("use a namespaced form ID, such as 'example:sorted-runs-v1'")
    FORMS[name] = matches
    return name


def matches(value: Any, forms: tuple[str, ...]) -> bool:
    """Whether ``value`` has one of ``forms``."""
    return ANY in forms or any(FORMS[f](value) for f in forms)


def forms_of(value: Any) -> tuple[str, ...]:
    """Every registered form ``value`` matches."""
    return tuple(name for name, m in FORMS.items() if m(value))


@dataclass(frozen=True)
class PathReference:
    """Paths bound to a step input; the step opens them. One path, or several read as one (a base and its stores)."""

    paths: tuple[Path, ...]

    @property
    def path(self) -> Path:
        """The one path."""
        if len(self.paths) != 1:
            raise ValueError(f"{self} has several paths")
        return self.paths[0]


@dataclass(frozen=True)
class Target:
    """Where a step writes.

    A step parameter annotated ``Target`` takes a path that must not exist. The step writes to a staged path, published
    with the plan's other targets only once every step has run.
    """

    path: Path


def _dask_blocks(value: Any, block_type: type | UnionType) -> bool:
    return isinstance(value, fau.DaskArray) and isinstance(value._meta, block_type)


NUMPY = register_form("annchain:numpy", lambda value: isinstance(value, np.ndarray))
SCIPY_CSR = register_form("annchain:scipy-csr", lambda value: isinstance(value, fau.csr_matrix | fau.csr_array))
SCIPY_CSC = register_form("annchain:scipy-csc", lambda value: isinstance(value, fau.csc_matrix | fau.csc_array))
DASK_NUMPY = register_form("annchain:dask-numpy", lambda value: _dask_blocks(value, np.ndarray))
DASK_CSR = register_form("annchain:dask-scipy-csr", lambda value: _dask_blocks(value, fau.csr_matrix | fau.csr_array))
DASK_CSC = register_form("annchain:dask-scipy-csc", lambda value: _dask_blocks(value, fau.csc_matrix | fau.csc_array))
ZARR_ARRAY = register_form("annchain:zarr-array", lambda value: isinstance(value, fau.ZarrArray))
