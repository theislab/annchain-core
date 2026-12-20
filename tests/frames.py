"""A worked example of a type: pandas DataFrames, whose fields are columns, with a load, a write and a step.

The docs show this file."""

from collections.abc import Iterable
from typing import cast

import anndata as ad
import pandas as pd
import zarr

from annchain_core import InputPaths, OutputPath, register_type, step
from annchain_core.fields import FieldHandler, SameFieldsAs


class FrameFieldHandler:
    """A field is one column, ``["ratio"]``."""

    def parse(self, field: object) -> tuple:
        if not isinstance(field, list | tuple) or len(field) != 1 or not isinstance(field[0], str):
            raise ValueError(f"a column is a list of one name, such as [ratio]; got {field!r}")
        return tuple(field)

    def fields(self, frame: pd.DataFrame) -> Iterable[tuple]:
        if not frame.columns.is_unique:
            raise ValueError("column names must be unique")
        return ((c,) for c in frame.columns)

    def select(self, frame: pd.DataFrame, fields: Iterable[tuple] | None) -> pd.DataFrame:
        if fields is None:
            return frame.copy()
        return frame.loc[:, frame.columns.isin([name for (name,) in fields])].copy()

    def put(self, frame: pd.DataFrame, field: tuple, column: pd.Series) -> None:
        frame[field[0]] = column


columns: FieldHandler[pd.DataFrame, tuple, pd.Series] = FrameFieldHandler()
register_type(pd.DataFrame, name="example:frame", handler=columns)


def _columns(g: zarr.Group) -> list[str]:
    return cast("list[str]", g.attrs["column-order"])


class FramePaths(InputPaths):
    """A frame's zarr store."""


class FramePathsFieldHandler:
    """A store's columns, from its metadata: the planner checks a plan before any data is read."""

    def parse(self, field):
        return FrameFieldHandler().parse(field)

    def fields(self, paths: FramePaths) -> Iterable[tuple]:
        g = zarr.open_group(paths.path, mode="r")
        return ((c,) for c in _columns(g))

    def select(self, paths: FramePaths, fields: Iterable[tuple] | None) -> FramePaths:
        return paths


register_type(FramePaths, name="example:frame-paths", handler=FramePathsFieldHandler())


@step(
    "example:read_frame",
    reads={"source": ["fields"]},
    outputs={"frame": (pd.DataFrame, SameFieldsAs("source"))},
)
def read_frame(source: FramePaths, *, fields: list[tuple] | None = None):
    """``fields`` of a stored frame (``None``: every column)."""
    g = zarr.open_group(source.path, mode="r")
    columns = [c for c in _columns(g) if fields is None or (c,) in fields]
    index = cast("pd.Index", ad.io.read_elem(g[cast("str", g.attrs["_index"])]))
    return pd.DataFrame({c: ad.io.read_elem(g[c]) for c in columns}, index=index)


@step("example:ratio", reads={"frame": ["num", "den"]}, writes={"frame": ["out"]})
def ratio(frame: pd.DataFrame, *, num: tuple, den: tuple, out: tuple):
    """``num / den``, as column ``out``.

    pandas division: a zero in ``den`` gives ``inf``, a missing value ``NaN``. Takes columns of any dtype pandas
    divides, in memory; ``out`` is a new column of their result dtype.

    Parameters
    ----------
    num
        The numerator column.
    den
        The denominator column.
    out
        The column to add.

    Examples
    --------
    - {step: "example:ratio", inputs: {frame: frame}, num: [hits], den: [total], out: [ratio]}
    """
    return {"out": frame[num[0]] / frame[den[0]]}


@step("example:write_frame", reads={"frame": ["fields"]})
def write_frame(frame: pd.DataFrame, *, target: OutputPath, fields: list[tuple] | None = None):
    """``fields`` of ``frame`` as a zarr store."""
    ad.io.write_elem(zarr.open_group(target.path, mode="w-"), "/", frame)  # "w-": fails if the path exists
