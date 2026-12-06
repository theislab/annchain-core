"""Registry of representations exchanged by step implementations."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from types import UnionType
from typing import Any, TypeGuard

import numpy as np
import zarr
from fast_array_utils import types as fau


@dataclass(frozen=True)
class _Type:
    matches: Callable[[Any], bool]
    opener: Callable[..., Any] | None
    writer: Callable[[Any, Path], None] | None


@dataclass(frozen=True)
class PathReference:
    """A local path carried as a typed value."""

    path: str | Path


TYPES: dict[str, _Type] = {}


def is_typed_source(src: Any) -> TypeGuard[Mapping[str, Any]]:
    """Whether a source supplies a registered type ID and a path."""
    return isinstance(src, Mapping) and {"type", "path"} <= src.keys() <= {"type", "path", "kwargs"}


def register_type(
    name: str,
    matches: Callable[[Any], bool],
    *,
    opener: Callable[..., Any] | None = None,
    writer: Callable[[Any, Path], None] | None = None,
) -> str:
    """Register a representation, its metadata-only predicate, and optional artifact I/O."""
    if ":" not in name:
        raise ValueError("use a namespaced type ID, such as 'example:sorted-runs-v1'")
    entry = _Type(matches, opener, writer)
    if TYPES.setdefault(name, entry) != entry:
        raise ValueError(f"type {name!r} is already registered")
    return name


def accepts(value: Any, forms: tuple[str, ...]) -> bool:
    """Check a value against the registered forms without loading its payload."""
    return any(TYPES[form].matches(value) for form in forms)


def forms_of(value: Any) -> tuple[str, ...]:
    """Every registered form a whole typed value matches."""
    return tuple(name for name, entry in TYPES.items() if entry.matches(value))


def opener_of(name: str) -> Callable[..., Any]:
    """Find a registered path opener."""
    if (entry := TYPES.get(name)) is None or entry.opener is None:
        raise ValueError(f"type {name!r} has no path opener")
    return entry.opener


def writer_of(name: str, where: str) -> Callable[[Any, Path], None]:
    """Find a registered artifact writer."""
    if (entry := TYPES.get(name)) is None or entry.writer is None:
        raise ValueError(f"{where} is a typed value with no writer for {name!r}")
    return entry.writer


def open_typed(name: str, path: str | Path, /, **kwargs: Any) -> Any:
    """Open an artifact and verify the advertised type before binding it."""
    value = opener_of(name)(Path(path), **kwargs)
    if not accepts(value, (name,)):
        raise TypeError(f"{path}: opener for {name!r} returned {type(value).__name__}, which does not match that type")
    return value


def writer_type(forms: tuple[str, ...], where: str) -> str:
    """Select the declared artifact type before an implementation runs."""
    if len(forms) != 1:
        raise ValueError(f"{where} must declare a single produced type to write an artifact, got {forms}")
    writer_of(forms[0], where)
    return forms[0]


def _dask_blocks(value: Any, block_type: type | UnionType) -> bool:
    return isinstance(value, fau.DaskArray) and isinstance(value._meta, block_type)


NUMPY = register_type("annchain:numpy", lambda value: isinstance(value, np.ndarray))
SCIPY_CSR = register_type("annchain:scipy-csr", lambda value: isinstance(value, fau.csr_matrix | fau.csr_array))
SCIPY_CSC = register_type("annchain:scipy-csc", lambda value: isinstance(value, fau.csc_matrix | fau.csc_array))
CSR_DATASET = register_type("annchain:csr-dataset", lambda value: isinstance(value, fau.CSRDataset))
CSC_DATASET = register_type("annchain:csc-dataset", lambda value: isinstance(value, fau.CSCDataset))
DASK_NUMPY = register_type("annchain:dask-numpy", lambda value: _dask_blocks(value, np.ndarray))
DASK_CSR = register_type("annchain:dask-scipy-csr", lambda value: _dask_blocks(value, fau.csr_matrix | fau.csr_array))
DASK_CSC = register_type("annchain:dask-scipy-csc", lambda value: _dask_blocks(value, fau.csc_matrix | fau.csc_array))


def _open_read_only(open_zarr: Callable[..., Any]) -> Callable[..., Any]:
    def opener(store: Path, /, **kwargs: Any) -> Any:
        if "mode" in kwargs:
            raise ValueError("zarr sources open read-only; remove 'mode' from kwargs")
        return open_zarr(store, mode="r", **kwargs)

    return opener


ZARR_ARRAY = register_type(
    "annchain:zarr-array", lambda value: isinstance(value, fau.ZarrArray), opener=_open_read_only(zarr.open_array)
)
PATH_REFERENCE = register_type(
    "annchain:path-reference", lambda value: isinstance(value, PathReference), opener=PathReference
)
ZARR_GROUP = register_type(
    "annchain:zarr-group", lambda value: isinstance(value, fau.ZarrGroup), opener=_open_read_only(zarr.open_group)
)
DASK_FORMS = (DASK_NUMPY, DASK_CSR, DASK_CSC)
CPU_ARRAYS = (NUMPY, SCIPY_CSR, SCIPY_CSC)
BACKED_ARRAYS = (ZARR_ARRAY, CSR_DATASET, CSC_DATASET)
"""Dense, CSR and CSC, in the same order in ``CPU_ARRAYS``, ``DASK_FORMS`` and ``BACKED_ARRAYS``."""
