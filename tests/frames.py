"""A worked example of a type: pandas DataFrames, whose fields are columns, with a load, a write and a step.

Frames are stored in zarr as anndata writes them, so a store's columns are in its metadata. Only the public API:
``register_type`` with a field handler, for frames and for their stores, ``step`` and ``implementation``, and
``OutputPath`` for the write. The docs show this file.
"""

from collections.abc import Iterable
from typing import Any, cast

import anndata as ad
import pandas as pd
import zarr

from annchain import InputPaths, OutputPath, implementation, register_type, step
from annchain.fields import ALL_FIELDS, Field, same_fields_as


class FrameFieldHandler:
    """A field is one column, ``["ratio"]``; ``[]`` is the whole frame."""

    def parse(self, f) -> Field:
        if not isinstance(f, list | tuple) or len(f) > 1 or not all(isinstance(c, str) for c in f):
            raise ValueError(f"a column is a list of one name, such as [ratio]; got {f!r}")
        return tuple(f)

    def fields(self, frame: pd.DataFrame) -> dict[Field, Any]:
        return {(c,): frame[c] for c in frame.columns}

    def select(self, frame: pd.DataFrame, fields: Iterable[Field]) -> Any:
        fields = list(fields)
        return frame[[c for c in frame.columns if ALL_FIELDS in fields or (c,) in fields]].copy()

    def put(self, frame: pd.DataFrame, f: Field, column) -> None:
        frame[f[0]] = column


register_type(pd.DataFrame, name="example:frame", handler=FrameFieldHandler())


def _columns(g: zarr.Group) -> list[str]:
    return cast("list[str]", g.attrs["column-order"])


class FramePaths(InputPaths):
    """A frame's zarr store."""


class FramePathsFieldHandler:
    """A store's columns, from its metadata: the planner checks a plan before any data is read."""

    parse = FrameFieldHandler.parse

    def fields(self, paths: FramePaths) -> dict[Field, Any]:
        g = zarr.open_group(paths.path, mode="r")
        return {(c,): g[c] for c in _columns(g)}

    def select(self, paths: FramePaths, fields: Iterable[Field]) -> FramePaths:
        return paths

    def put(self, paths: FramePaths, f: Field, column) -> None:
        raise TypeError("a store is not changed in place")


register_type(FramePaths, name="example:frame-paths", handler=FramePathsFieldHandler())


@step(
    "example:read_frame",
    default="anndata",
    reads={"source": ["fields"]},
    outputs={"frame": (pd.DataFrame, same_fields_as("source"))},
)
def read_frame(source: FramePaths, *, fields: list[Field] = [ALL_FIELDS]):  # noqa: B006
    """``fields`` of a stored frame."""


@implementation(read_frame, name="anndata", accepts={}, produces={})
def _read_frame(source, *, fields):
    g = zarr.open_group(source.path, mode="r")
    columns = [c for c in _columns(g) if ALL_FIELDS in fields or (c,) in fields]
    return pd.DataFrame({c: ad.io.read_elem(g[c]) for c in columns}, index=ad.io.read_elem(g[g.attrs["_index"]]))


@step("example:add_ratio", default="pandas", reads={"frame": ["num", "den"]}, writes={"frame": ["out"]})
def add_ratio(frame: pd.DataFrame, *, num: Field, den: Field, out: Field):
    """``num / den``, as column ``out``."""


@implementation(add_ratio, name="pandas", accepts={}, produces={})
def _add_ratio(frame, *, num, den, out):
    frame[out[0]] = frame[num[0]] / frame[den[0]]


@step("example:write_frame", default="anndata", reads={"frame": ["fields"]})
def write_frame(frame: pd.DataFrame, *, target: OutputPath, fields: list[Field] = [ALL_FIELDS]):  # noqa: B006
    """``fields`` of ``frame`` as a zarr store."""


@implementation(write_frame, name="anndata", accepts={}, produces={})
def _write_frame(frame, *, target, fields):
    ad.io.write_elem(zarr.open_group(target.path, mode="w"), "/", frame)
