"""Open resources whose paths are supplied by other steps."""

from typing import Any

from annchain._step import step, typed
from annchain.types import PATH_REFERENCE, ZARR_GROUP, PathReference, open_typed


@step("open_group", inputs={"source": typed(PATH_REFERENCE)}, outputs={"group": typed(ZARR_GROUP)})
def open_group(source: PathReference, *, kwargs: dict[str, Any] | None = None):
    """Open a Zarr group read-only with the same opener as a typed plan input."""
    return open_typed(ZARR_GROUP, source.path, **(kwargs or {}))
