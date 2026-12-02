from __future__ import annotations

from typing import Any

import numpy as np
import scipy.sparse as sp

from annchain._fields import Field, get, put
from annchain._step import anndata, step


@step("add_normalized", inputs={"adata": anndata(reads=["use"])}, outputs={"adata": anndata(writes=["out"])})
def add_normalized(adata, *, use: Field, out: Field, target_sum: float = 1e4, log1p: bool = True) -> None:
    """Each row scaled to ``target_sum`` total counts, then ``log1p``; sparse stays sparse."""
    x: Any = get(adata, use)
    sparse = sp.issparse(x)  # a plain bool: branching on issparse() itself narrows the type too far for mypy
    total = np.asarray(x.sum(1)).ravel()
    scale = np.divide(target_sum, total, out=np.zeros_like(total, dtype=np.float64), where=total > 0)
    y: Any = sp.csr_matrix(sp.diags(scale) @ x) if sparse else np.asarray(x, dtype=np.float64) * scale[:, None]
    if log1p:
        y = y.log1p() if sparse else np.log1p(y)
    put(adata, out, y.astype(np.float32))
