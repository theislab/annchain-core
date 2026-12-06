"""Runtime validation and preparation of live AnnData fields."""

import copy
from typing import Any

import numpy as np
import pandas as pd
from fast_array_utils import types as fau

from annchain._anndata._forms import compatible_dask_forms
from annchain._fields import Field
from annchain.types import accepts


def _is_lazy(value: Any) -> bool:
    return isinstance(value, fau.DaskArray | fau.ZarrArray | fau.CSDataset)


def input_matches(value: Any, forms: tuple[str, ...]) -> bool:
    return accepts(value, forms) or accepts(value, compatible_dask_forms(forms))


def validate_output(value: Any, forms: tuple[str, ...], where: str) -> None:
    if forms and not accepts(value, forms):
        raise TypeError(f"{where} must match {forms}")
    if not forms and _is_lazy(value):
        raise TypeError(f"{where} is lazy or on-disk; declare its output form")


def prepare_field(
    value: Any,
    forms: tuple[str, ...],
    *,
    cache: dict[tuple[int, Field], Any] | None,
    key: tuple[int, Field],
    where: str,
) -> Any:
    """Pass an accepted representation through or read it once for eager consumers."""
    if not _is_lazy(value) or (forms and accepts(value, forms)):
        return value
    if cache is not None and key in cache:
        result = cache[key]
    else:
        if hasattr(value, "compute"):
            result = value.compute()
        elif hasattr(value, "to_memory"):
            result = value.to_memory()
        else:
            result = value[...]
        if cache is not None:
            cache[key] = result
    if forms and not accepts(result, forms):
        raise TypeError(f"{where} must match {forms}")
    return result


def read_only(value) -> Any:
    """``value`` shared, not copied, but read-only where it is an array; anything else is a copy."""
    if isinstance(value, np.ndarray):
        value = value.view()
        value.flags.writeable = False
    elif isinstance(value, fau.CSBase):
        shared = copy.copy(value)  # the same arrays, index dtypes included, and the same cached flags
        shared.data, shared.indices, shared.indptr = (read_only(a) for a in (value.data, value.indices, value.indptr))
        value = shared
    elif isinstance(value, pd.DataFrame | dict | list):  # a change in place is lost rather than refused
        value = copy.deepcopy(value)
    return value
