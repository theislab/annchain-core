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
EVERY_MEMBER = object()  # private to Collection: matches any member key in within()


def within(f: Field, prefix: Field) -> bool:
    """Whether field ``f`` is ``prefix`` or under it; :data:`EVERY_MEMBER` in ``prefix`` matches any member."""
    return len(f) >= len(prefix) and all(p is EVERY_MEMBER or p == k for p, k in zip(prefix, f, strict=False))


def missing(wanted: Iterable[Field], have: Iterable[Field]) -> list[Field]:
    """The fields of ``wanted`` with none of ``have`` under them."""
    have = list(have)
    return [w for w in wanted if not any(within(h, w) for h in have)]


def outside(have: Iterable[Field], declared: Iterable[Field]) -> list[Field]:
    """The fields of ``have`` under none of ``declared``."""
    declared = list(declared)
    return [h for h in have if not any(within(h, d) for d in declared)]


def show(f: Field) -> str:
    """``f`` as in messages: ``[obsm, pca]``."""
    return "[" + ", ".join("null" if k is None else "*" if k is EVERY_MEMBER else str(k) for k in f) + "]"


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

    def holds(self, value: Any) -> bool:
        """Whether ``value`` is of this type: checked by its fields if they can, else with ``isinstance``."""
        if (holds := getattr(self.fields, "holds", None)) is not None:
            return holds(value)
        try:
            return isinstance(value, self.cls)
        except TypeError:  # an unregistered generic, such as list[int]: its container only
            return isinstance(value, self.cls.__origin__)


TYPES: dict[type, Type] = {}
_loaded = False


def register_type(cls: Any, *, name: str, fields: Fields | None = None) -> Any:
    """Register class ``cls``, or a generic such as ``list[ad.AnnData]``, as type ``name``.

    ``fields`` for a type made of fields.
    """
    if ":" not in name:
        raise ValueError("use a namespaced type name, such as 'anndata:anndata'")
    if cls in TYPES and TYPES[cls].name != name:
        raise ValueError(f"{cls.__qualname__} is already registered as {TYPES[cls].name!r}")
    TYPES[cls] = Type(cls, name, fields)
    return cls


def type_of(annotation: Any) -> Type:
    """The registered type of a class (loading the ``annchain.types`` entry points once); else opaque."""
    global _loaded
    if annotation not in TYPES and not _loaded:
        _loaded = True
        for ep in entry_points(group="annchain.types"):
            ep.load()
    if annotation in TYPES:
        return TYPES[annotation]
    for c in annotation.__mro__ if isinstance(annotation, type) else ():
        if c in TYPES:
            return TYPES[c]
    if isinstance(annotation, UnionType):
        return Type(annotation, " | ".join(a.__qualname__ for a in annotation.__args__))
    return Type(annotation, getattr(annotation, "__qualname__", repr(annotation)))


class Collection:
    """The fields of a list or dict of one fielded type, registered explicitly.

    ``register_type(list[ad.AnnData], name="anndata:list", fields=Collection(list, ad.AnnData))``. A field is the
    member (position or key) then the member's field. A field declared on the collection, such as ``[obsm, pca]``, is
    that field of every member: ``(EVERY_MEMBER, "obsm", "pca")``.
    """

    def __init__(self, container: type, member: type) -> None:
        self.container, self.member = container, member

    @property
    def _fields(self) -> Fields:
        if (fs := type_of(self.member).fields) is None:
            raise TypeError(f"{self.member.__qualname__} has no registered fields")
        return fs

    def _items(self, value: Any) -> Iterable[tuple[Any, Any]]:
        return value.items() if isinstance(value, dict) else enumerate(value)

    def holds(self, value: Any) -> bool:
        """A container of members."""
        return isinstance(value, self.container) and all(isinstance(v, self.member) for _, v in self._items(value))

    def parse(self, f: Any) -> Field:
        """The field of every member."""
        return (EVERY_MEMBER, *self._fields.parse(f))

    def fields(self, value: Any) -> dict[Field, Any]:
        """Each member's fields, under its position or key."""
        return {(m, *f): el for m, v in self._items(value) for f, el in self._fields.fields(v).items()}

    def select(self, value: Any, fields: Iterable[Field]) -> Any:
        """Each member with its fields among ``fields``; a missing field names the member."""
        fields = list(fields)
        out = {}
        for m, v in self._items(value):
            mine = [f[1:] for f in fields if len(f) == 0 or f[0] is EVERY_MEMBER or f[0] == m]
            have = self._fields.fields(v)
            if lacking := [show(f) for f in missing(mine, have) if f]:
                raise KeyError(f"[{m}] has no {lacking}")
            out[m] = self._fields.select(v, mine)
        return out if isinstance(value, dict) else [out[i] for i in range(len(value))]

    def put(self, value: Any, field: Field, element: Any) -> None:
        """Add ``element`` to the member ``field`` starts with."""
        self._fields.put(value[field[0]], field[1:], element)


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

    def __init__(self, paths: str | Path | Iterable[str | Path]) -> None:
        paths = [paths] if isinstance(paths, str | Path) else paths
        object.__setattr__(self, "paths", tuple(Path(p) for p in paths))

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
