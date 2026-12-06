"""AnnData compatibility for sequence items coerced to an array before writing."""

from collections.abc import Mapping
from typing import Any

import numpy as np
import zarr
from anndata._io.specs.registry import _REGISTRY, IORegistryError, Writer
from anndata.compat import has_xp


def check_sequence_items(value: Any, where: str) -> None:
    """Catch unsupported objects a list or tuple can silently coerce instead of writing."""
    writer = Writer(_REGISTRY)
    pending = [(value, False)]
    seen: set[tuple[int, bool]] = set()
    while pending:
        item, in_sequence = pending.pop()
        if in_sequence and not (has_xp(item) and not (isinstance(item, np.ndarray) or np.isscalar(item))):
            try:
                writer.find_write_func(zarr.Group, item, frozenset())
            except IORegistryError as error:
                raise TypeError(
                    f"{where} contains a {type(item).__name__} in a sequence, which AnnData cannot write"
                ) from error
        if isinstance(item, Mapping | list | tuple) and (key := (id(item), in_sequence)) not in seen:
            seen.add(key)
            if isinstance(item, Mapping):
                pending.extend((child, in_sequence) for child in item.values())
            else:
                pending.extend((child, True) for child in item)
