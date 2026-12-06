"""Runtime validation and preparation of live AnnData fields."""

import copy
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
from fast_array_utils import types as fau

from annchain._anndata._forms import conversions_to
from annchain._fields import Field
from annchain.types import accepts


def _is_lazy(value: Any) -> bool:
    return isinstance(value, fau.DaskArray | fau.ZarrArray | fau.CSDataset)


def _conversion(value: Any, forms: tuple[str, ...]) -> Callable[[Any], Any] | None:
    return next((convert for source, convert in conversions_to(forms) if accepts(value, (source,))), None)


def input_matches(value: Any, forms: tuple[str, ...]) -> bool:
    return not forms or accepts(value, forms) or _conversion(value, forms) is not None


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
    """Pass through unconstrained fields and run requested conversions once."""
    if not forms or accepts(value, forms):
        return value
    if cache is not None and key in cache:
        result = cache[key]
    else:
        convert = _conversion(value, forms)
        if convert is None:
            raise TypeError(f"{where} must match {forms}")
        result = convert(value)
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
