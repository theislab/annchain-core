"""Open a path in a step, so how it is opened is a checked parameter."""

from __future__ import annotations

import zarr

from annchain._step import TypedPort, step
from annchain.types import PATH_REFERENCE, ZARR_ARRAY, ZARR_GROUP, PathReference


@step(
    "annchain:open_zarr",
    inputs={"source": TypedPort(PATH_REFERENCE)},
    outputs={"zarr": TypedPort((ZARR_GROUP, ZARR_ARRAY))},
    impl="zarr",
)
def open_zarr(source: PathReference, *, path: str = ""):
    """``source`` opened read-only, a group or an array; ``path`` selects one inside it."""
    return zarr.open(source.path, mode="r", path=path)
