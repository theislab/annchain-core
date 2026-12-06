"""Registry of representations exchanged by step implementations."""

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, TypeGuard

import dask.array as da
import numpy as np
import scipy.sparse as sp
import zarr
from anndata.abc import CSCDataset, CSRDataset

TYPES: dict[str, Callable[[Any], bool]] = {}
OPENERS: dict[str, Callable[[Path], Any]] = {}
WRITERS: dict[str, Callable[[Any, Path], None]] = {}


def is_typed_source(src: Any) -> TypeGuard[Mapping[str, Any]]:
    """Whether a source supplies a registered type ID and a path."""
    return isinstance(src, Mapping) and set(src) == {"type", "path"}


def register_type(
    name: str,
    matches: Callable[[Any], bool],
    *,
    opener: Callable[[Path], Any] | None = None,
    writer: Callable[[Any, Path], None] | None = None,
) -> str:
    """Register a representation, its metadata-only predicate, and optional artifact I/O."""
    if ":" not in name:
        raise ValueError("use a namespaced type ID, such as 'example:sorted-runs-v1'")
    if name in TYPES and TYPES[name] is not matches:
        raise ValueError(f"type {name!r} is already registered")
    TYPES[name] = matches
    if opener is not None:
        OPENERS[name] = opener
    if writer is not None:
        WRITERS[name] = writer
    return name


def accepts(value: Any, forms: tuple[str, ...]) -> bool:
    """Check a value against the registered forms without loading its payload."""
    return any(TYPES[form](value) for form in forms)


def is_lazy(value: Any) -> bool:
    """Whether an AnnData element requires reading or computing before use."""
    return isinstance(value, da.Array | zarr.Array | CSRDataset | CSCDataset)


def open_typed(name: str, path: str | Path) -> Any:
    """Open an artifact and verify the advertised type before binding it."""
    if name not in OPENERS:
        raise ValueError(f"{path}: type {name!r} has no path opener")
    value = OPENERS[name](Path(path))
    if not accepts(value, (name,)):
        raise TypeError(f"{path}: opener for {name!r} returned {type(value).__name__}, which does not match that type")
    return value


def writer_type(forms: tuple[str, ...], where: str) -> str:
    """Select the declared artifact type before an implementation runs."""
    if len(forms) != 1:
        raise ValueError(f"{where} must declare a single produced type to write an artifact, got {forms}")
    if forms[0] not in WRITERS:
        raise ValueError(f"{where} is a typed value with no writer for {forms[0]!r}")
    return forms[0]


def _dask_blocks(value: Any, block_type: type | tuple[type, ...]) -> bool:
    return isinstance(value, da.Array) and isinstance(value._meta, block_type)


NUMPY = register_type("annchain:numpy", lambda value: isinstance(value, np.ndarray))
SCIPY_CSR = register_type("annchain:scipy-csr", lambda value: isinstance(value, sp.csr_matrix | sp.csr_array))
SCIPY_CSC = register_type("annchain:scipy-csc", lambda value: isinstance(value, sp.csc_matrix | sp.csc_array))
CSR_DATASET = register_type("annchain:csr-dataset", lambda value: isinstance(value, CSRDataset))
CSC_DATASET = register_type("annchain:csc-dataset", lambda value: isinstance(value, CSCDataset))
DASK_NUMPY = register_type("annchain:dask-numpy", lambda value: _dask_blocks(value, np.ndarray))
DASK_CSR = register_type("annchain:dask-scipy-csr", lambda value: _dask_blocks(value, (sp.csr_matrix, sp.csr_array)))
DASK_CSC = register_type("annchain:dask-scipy-csc", lambda value: _dask_blocks(value, (sp.csc_matrix, sp.csc_array)))
ZARR_ARRAY = register_type(
    "annchain:zarr-array",
    lambda value: isinstance(value, zarr.Array),
    opener=lambda path: zarr.open_array(path, mode="r"),
)
ZARR_GROUP = register_type(
    "annchain:zarr-group",
    lambda value: isinstance(value, zarr.Group),
    opener=lambda path: zarr.open_group(path, mode="r"),
)
DASK_FORMS = (DASK_NUMPY, DASK_CSR, DASK_CSC)
CPU_ARRAYS = (NUMPY, SCIPY_CSR, SCIPY_CSC)
CPU_FOR_DASK = dict(zip(DASK_FORMS, CPU_ARRAYS, strict=True))
