"""Steps that reshape: their output is a new AnnData, and the input stays as it was."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import pandas as pd

from annchain._fields import Field
from annchain._fields import mask as as_mask
from annchain._step import ALL, anndata, same_as, step


def _check_select(p) -> None:
    if p["axis"] not in ("obs", "var"):
        raise ValueError(f"axis is obs or var, not {p['axis']!r}")
    if p["names"] is not None and p["mask"] is not None:
        raise TypeError("give names or mask, not both")
    if p["mask"] is not None and p["mask"][0] != p["axis"]:
        raise ValueError(f"a mask for {p['axis']} is a {p['axis']} field, got {list(p['mask'])}")


@step(
    "select",
    inputs={"adata": anndata(reads=[ALL, "mask"])},
    outputs={"selected": anndata(fields=same_as("adata"))},
    check=_check_select,
)
def select(
    adata,
    *,
    axis: str = "obs",
    names: Sequence[str] | None = None,
    mask: Field | None = None,
    rename: Mapping[str, str] | None = None,
):
    """Select and optionally rename rows or columns.

    The rows (``axis="obs"``) or columns (``"var"``) a boolean ``mask`` field or a ``names`` list picks, in that
    order, so inputs selected with one list line up. ``rename`` then renames some of them. Without ``names`` and
    ``mask``, everything is kept (a pure rename).
    """
    index: pd.Index = getattr(adata, f"{axis}_names")
    if mask is not None:
        keep: pd.Index = index[as_mask(adata, mask)]
    elif names is not None:
        keep = pd.Index([str(n) for n in names])
        if len(missing := keep.difference(index)):
            raise KeyError(f"{len(missing)} {axis} names are not there, e.g. {list(missing[:3])}")
        if keep.has_duplicates:
            raise ValueError("names repeat")
    else:
        keep = index
    if not len(keep):
        raise ValueError(f"nothing selected along {axis}")
    out = _select_axis(adata, axis, keep)
    if rename:
        current = getattr(out, f"{axis}_names")
        if unknown := sorted(set(rename) - set(current)):
            raise KeyError(f"rename names {unknown}, which are not selected")
        new = current.map(lambda n: rename.get(n, n))
        if new.has_duplicates:
            raise ValueError(f"rename makes {axis} names repeat: {sorted(new[new.duplicated()])}")
        setattr(out, f"{axis}_names", new)
    return out


def _select_axis(adata, axis, indexer):
    return (adata[indexer] if axis == "obs" else adata[:, indexer]).copy()


def _sort_fields(params):
    axis, by = params["axis"], params["by"]
    if axis not in ("obs", "var"):
        raise ValueError(f"axis must be obs or var, got {axis!r}")
    keys = [by] if isinstance(by, str) else by
    if not isinstance(keys, (list, tuple)) or not keys or not all(isinstance(k, str) and k for k in keys):
        raise ValueError("by must be a column name or a nonempty list of column names")
    return [(axis, key) for key in keys]


@step(
    "sort", inputs={"adata": anndata(reads=[ALL, _sort_fields])}, outputs={"sorted": anndata(fields=same_as("adata"))}
)
def sort(adata, *, by: str | Sequence[str], axis: str = "obs"):
    """Stably order cells or features by metadata columns, preserving ties in source order."""
    frame = getattr(adata, axis).reset_index(drop=True)
    order = frame.sort_values(list(by) if not isinstance(by, str) else by, kind="stable").index.to_numpy()
    return _select_axis(adata, axis, order)


@step("materialize", inputs={"adata": anndata(reads=ALL)}, outputs={"materialized": anndata(fields=same_as("adata"))})
def materialize(adata):
    """The whole object as a new AnnData: written whole, not as an output store."""
    return adata  # A whole-object read already owns a copy.
