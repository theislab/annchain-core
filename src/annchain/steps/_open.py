"""Open a path in a step, so how it is opened is a checked parameter."""

from __future__ import annotations

import zarr

from annchain._step import implementation, step
from annchain.types import ANY, PathReference


@step("annchain:open_zarr", outputs={"zarr": zarr.Group | zarr.Array})
def open_zarr(source: PathReference, *, path: str = ""):
    """``source`` opened read-only, a group or an array; ``path`` selects one inside it."""


@implementation(open_zarr, name="zarr", accepts=ANY, produces=ANY)
def _open_zarr(source, *, path):
    return zarr.open(source.path, mode="r", path=path)
