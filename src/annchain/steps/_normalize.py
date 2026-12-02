from __future__ import annotations

import numpy as np

from annchain._fields import Field, get, put
from annchain._step import anndata, step


@step("add_normalized", inputs={"adata": anndata(reads=["use"])}, outputs={"adata": anndata(writes=["out"])})
def add_normalized(adata, *, use: Field, out: Field, target_sum: float = 1e4, log1p: bool = True) -> None:
    """Each row scaled to ``target_sum`` total counts, then ``log1p`` (scanpy's); sparse stays sparse."""
    import anndata as ad
    import scanpy as sc

    y = sc.pp.normalize_total(ad.AnnData(get(adata, use)), target_sum=target_sum, inplace=False)["X"]
    if log1p:
        y = sc.pp.log1p(y)
    put(adata, out, y.astype(np.float32))
