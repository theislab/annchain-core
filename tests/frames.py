"""A worked example of a type: pandas DataFrames, whose fields are columns, with a load, a write and a step.

Only the public API: ``register_type`` with a field handler, ``step`` and ``implementation``, ``InputPaths`` for
the load and ``OutputPath`` for the write. The docs show this file.
"""

from collections.abc import Iterable
from typing import Any

import pandas as pd

from annchain import InputPaths, OutputPath, implementation, register_type, step
from annchain.fields import ALL_FIELDS, Field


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


def _columns(source: InputPaths, *, fields) -> dict[Field, tuple[str, ...]]:
    """The CSV's columns, from its header only: the planner checks a plan before any data is read."""
    return {(c,): () for c in pd.read_csv(source.path, nrows=0).columns}


@step("example:read_csv", default="pandas", outputs={"frame": (pd.DataFrame, ["fields"])}, stored=_columns)
def read_csv(source: InputPaths, *, fields: list[Field] = [ALL_FIELDS]):  # noqa: B006
    """``fields`` of a CSV file."""


@implementation(read_csv, name="pandas", accepts={}, produces={})
def _read_csv(source, *, fields):
    frame = pd.read_csv(source.path)
    return frame if ALL_FIELDS in fields else frame[[f[0] for f in fields]]


@step("example:add_ratio", default="pandas", reads={"frame": ["num", "den"]}, writes={"frame": ["out"]})
def add_ratio(frame: pd.DataFrame, *, num: Field, den: Field, out: Field):
    """``num / den``, as column ``out``."""


@implementation(add_ratio, name="pandas", accepts={}, produces={})
def _add_ratio(frame, *, num, den, out):
    frame[out[0]] = frame[num[0]] / frame[den[0]]


@step("example:write_csv", default="pandas", reads={"frame": ["fields"]})
def write_csv(frame: pd.DataFrame, *, target: OutputPath, fields: list[Field] = [ALL_FIELDS]):  # noqa: B006
    """``fields`` of ``frame`` as a CSV file."""


@implementation(write_csv, name="pandas", accepts={}, produces={})
def _write_csv(frame, *, target, fields):
    frame.to_csv(target.path, index=False)
