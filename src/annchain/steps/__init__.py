"""Built-in steps. ``add_*`` only add fields; ``select`` and ``materialize`` make a new AnnData."""

from annchain.steps._fitted import add_pca, add_whitening, add_zscore
from annchain.steps._labels import add_mask, add_split_labels
from annchain.steps._normalize import add_normalized
from annchain.steps._ops import materialize, select, sort
from annchain.steps._sources import open_group

__all__ = [
    "add_mask",
    "add_normalized",
    "add_pca",
    "add_split_labels",
    "add_whitening",
    "add_zscore",
    "materialize",
    "open_group",
    "select",
    "sort",
]
