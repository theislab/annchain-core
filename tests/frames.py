"""A worked example of a type: pandas DataFrames, whose fields are columns, with a load, a write and a step.

Frames are stored in zarr as anndata writes them, so a store's columns are in its metadata. Only the public API:
``register_type`` with a field handler, for frames and for their stores, ``step``, and
``OutputPath`` for the write. The docs show this file.
"""

from collections.abc import Iterable
from typing import Any, cast

import anndata as ad
import pandas as pd
import zarr

from annchain import InputPaths, OutputPath, register_type, step
from annchain.fields import Field, SameFieldsAs


class FrameFieldHandler:
    """A field is one column, ``["ratio"]``."""

    def parse(self, f) -> Field:
        if not isinstance(f, list | tuple) or len(f) != 1 or not isinstance(f[0], str):
            raise ValueError(f"a column is a list of one name, such as [ratio]; got {f!r}")
        return tuple(f)

    def fields(self, frame: pd.DataFrame) -> dict[Field, Any]:
        return {(c,): frame[c] for c in frame.columns}

    def select(self, frame: pd.DataFrame, fields: Iterable[Field] | None) -> Any:
        fields = None if fields is None else list(fields)
        return frame[[c for c in frame.columns if fields is None or (c,) in fields]].copy()

    def put(self, frame: pd.DataFrame, f: Field, column) -> None:
        frame[f[0]] = column


register_type(pd.DataFrame, name="example:frame", handler=FrameFieldHandler())


def _columns(g: zarr.Group) -> list[str]:
    return cast("list[str]", g.attrs["column-order"])


class FramePaths(InputPaths):
    """A frame's zarr store."""


class FramePathsFieldHandler:
    """A store's columns, from its metadata: the planner checks a plan before any data is read."""

    def parse(self, f):
        return FrameFieldHandler().parse(f)

    def fields(self, paths: FramePaths) -> dict[Field, Any]:
        g = zarr.open_group(paths.path, mode="r")
        return {(c,): g[c] for c in _columns(g)}

    def select(self, paths: FramePaths, fields: Iterable[Field] | None) -> FramePaths:
        return paths


register_type(FramePaths, name="example:frame-paths", handler=FramePathsFieldHandler())


@step(
    "example:read_frame",
    reads={"source": ["fields"]},
    outputs={"frame": (pd.DataFrame, SameFieldsAs("source"))},
)
def read_frame(source: FramePaths, *, fields: list[Field] | None = None):
    """``fields`` of a stored frame (``None``: every column)."""
    g = zarr.open_group(source.path, mode="r")
    columns = [c for c in _columns(g) if fields is None or (c,) in fields]
    index = cast("pd.Index", ad.io.read_elem(g[cast("str", g.attrs["_index"])]))
    return pd.DataFrame({c: ad.io.read_elem(g[c]) for c in columns}, index=index)


@step("example:add_ratio", reads={"frame": ["num", "den"]}, writes={"frame": ["out"]})
def add_ratio(frame: pd.DataFrame, *, num: Field, den: Field, out: Field):
    """``num / den``, as column ``out``.

    pandas division: a zero in ``den`` gives ``inf``, a missing value ``NaN``.

    Parameters
    ----------
    num
        The numerator column.
    den
        The denominator column.
    out
        The column to add.

    Notes
    -----
    Takes columns of any dtype pandas divides, in memory; ``out`` is a new column of their result dtype.

    Examples
    --------
    - {step: "example:add_ratio", inputs: {frame: frame}, num: [hits], den: [total], out: [ratio]}
    """
    frame[out[0]] = frame[num[0]] / frame[den[0]]


@step("example:write_frame", reads={"frame": ["fields"]})
def write_frame(frame: pd.DataFrame, *, target: OutputPath, fields: list[Field] | None = None):
    """``fields`` of ``frame`` as a zarr store."""
    ad.io.write_elem(zarr.open_group(target.path, mode="w-"), "/", frame)  # "w-": fails if the path exists
