"""Field identifiers for AnnData and DataFrames.

Field ids. An AnnData field is :mod:`anndata.acc`'s JSON list (``["obsm", "pca"]``, ``["layers", None]`` for X); a
DataFrame field is a one-item list naming a column (``["delta"]``). The only notation: an acc reference is accepted in
Python and becomes its list.
"""

from __future__ import annotations

import json
from typing import Any

SLOTS = ("obs", "var", "obsm", "varm", "obsp", "varp", "layers", "uns")
X = ("layers", None)

Field = tuple
"""``(slot, key)`` for AnnData, ``(column,)`` for a DataFrame."""


def show(f: Field) -> str:
    return json.dumps(list(f))


def afield(f: Any) -> Field:
    """An AnnData field from its JSON list or an :mod:`anndata.acc` reference."""
    if isinstance(f, str):
        raise TypeError(f"fields are JSON lists, e.g. [obsm, pca] or [layers, null] for X; got the string {f!r}")
    if not isinstance(f, list | tuple):
        from anndata.acc import A

        f = A.to_json(f)[:2]
    if len(f) != 2:
        raise ValueError(f"an AnnData field is [slot, key], got {f!r}")
    slot, key = f
    if slot not in SLOTS or (key is None and slot != "layers") or not (key is None or (isinstance(key, str) and key)):
        raise ValueError(f"not an AnnData field: {f!r}; slot one of {SLOTS}, key a name (null only for X)")
    return (slot, key)


def cfield(f: Any) -> Field:
    """A DataFrame field: ``[column]``."""
    if not (isinstance(f, list | tuple) and len(f) == 1 and isinstance(f[0], str) and f[0]):
        raise ValueError(f"a DataFrame field is [column], got {f!r}")
    return (f[0],)


def get(adata, f: Field) -> Any:
    return adata.X if f == X else getattr(adata, f[0])[f[1]]


def put(adata, f: Field, value) -> None:
    if f == X:
        adata.X = value
    else:
        getattr(adata, f[0])[f[1]] = value


RAW_ERROR = "Whole-object reads do not support AnnData.raw. Explicitly remove .raw from a copy to continue."


def fields_of(adata) -> set[Field]:
    """The fields an in-memory AnnData holds."""
    out = {X} if adata.X is not None else set()
    out |= {(df, c) for df in ("obs", "var") for c in getattr(adata, df).columns}
    for slot in ("obsm", "varm", "obsp", "varp", "layers", "uns"):
        out |= {(slot, k) for k in getattr(adata, slot).keys()}
    return out


def columns_of(df) -> set[Field]:
    return {(c,) for c in df.columns}


def mask(adata, f: Field) -> Any:
    """A boolean field as a numpy array; anything else is refused rather than cast."""
    import numpy as np

    values = np.asarray(get(adata, f))
    if values.dtype != bool:
        raise TypeError(f"{show(f)} is a mask, so boolean; it is {values.dtype} (make one with add_mask)")
    return values
