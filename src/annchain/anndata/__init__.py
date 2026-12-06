"""AnnData: the ``anndata:anndata`` type and its fields, and the steps that load, write and reshape it.

``anndata:load`` and ``anndata:write`` read and write zarr (or ``.h5ad``) stores; ``anndata:select``, ``anndata:sort``
and ``anndata:concat`` make a new AnnData. Analysis steps are in plugins such as ``annchain-anndata``.
"""

from annchain.anndata._fields import AnnDataFieldAccess
from annchain.anndata._io import load, write
from annchain.anndata._ops import concat, select, sort

__all__ = ["AnnDataFieldAccess", "concat", "load", "select", "sort", "write"]
