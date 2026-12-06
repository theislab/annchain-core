"""AnnData field representations available to planning, from metadata alone."""

from collections.abc import Callable, Iterator
from typing import Any

from annchain.types import (
    CSC_DATASET,
    CSR_DATASET,
    DASK_CSC,
    DASK_CSR,
    DASK_NUMPY,
    NUMPY,
    SCIPY_CSC,
    SCIPY_CSR,
    ZARR_ARRAY,
    ZARR_GROUP,
)

_CONVERSIONS: dict[str, tuple[str, Callable[[Any], Any]]] = {
    DASK_NUMPY: (NUMPY, lambda value: value.compute()),
    DASK_CSR: (SCIPY_CSR, lambda value: value.compute()),
    DASK_CSC: (SCIPY_CSC, lambda value: value.compute()),
    ZARR_ARRAY: (NUMPY, lambda value: value[...]),
    CSR_DATASET: (SCIPY_CSR, lambda value: value.to_memory()),
    CSC_DATASET: (SCIPY_CSC, lambda value: value.to_memory()),
}
_ARRAY_FORMS = {
    "array": (NUMPY, DASK_NUMPY, ZARR_ARRAY),
    "csr_matrix": (SCIPY_CSR, DASK_CSR, CSR_DATASET),
    "csc_matrix": (SCIPY_CSC, DASK_CSC, CSC_DATASET),
}
_STORED_ARRAY_FORMS = {item for forms in _ARRAY_FORMS.values() for item in forms} | {ZARR_GROUP}


def field_satisfies(form: str | None, accepted: tuple[str, ...]) -> bool:
    """Whether the adapter can deliver a field to a reader."""
    if not accepted or form in accepted:
        return True
    return form is not None and form in _CONVERSIONS and _CONVERSIONS[form][0] in accepted


def conversions_to(accepted: tuple[str, ...]) -> Iterator[tuple[str, Callable[[Any], Any]]]:
    for source, (target, convert) in _CONVERSIONS.items():
        if target in accepted:
            yield source, convert


def choose_load_mode(
    encoding: str | None,
    readers: list[tuple[str, tuple[str, ...]]],
    *,
    can_back: bool,
    whole: bool,
    where: str,
) -> str | bool:
    """Choose one store load that can serve all readers of a field."""
    eager, lazy, backed = _ARRAY_FORMS.get(encoding or "") or (None, None, None)
    options: list[tuple[str | bool, str | None]] = [(False, eager)]
    if eager is not None and can_back:
        if lazy is not None and any(lazy in forms for _, forms in readers):
            options.insert(0, ("dask", lazy))
        if not whole:
            options.append((True, backed))
    for mode, form in options:
        if all(
            field_satisfies(form, forms) or (not mode and bool(set(forms) - _STORED_ARRAY_FORMS))
            for _, forms in readers
        ):
            return mode
    expected = "; ".join(f"{label} expected {forms}" for label, forms in readers)
    available = tuple(form for _, form in options if form is not None) or ("eager value",)
    raise ValueError(f"{where} can load as {available}; {expected}")
