"""Fit transforms on selected rows.

Transforms fitted on the ``mask_obs`` rows and applied to every row. What they fitted is kept in ``uns`` under
their ``out`` key: what applying them to new rows, or mapping back, needs.
"""

from __future__ import annotations

import numpy as np

from annchain._fields import Field, get, mask, put
from annchain._step import anndata, step

# ponytail: dense, in memory; stream a covariance (as cf-train's pca.py) for data that does not fit


def _dense(adata, use: Field) -> np.ndarray:
    x = get(adata, use)
    return np.asarray(x.toarray() if hasattr(x, "toarray") else x, dtype=np.float64)


def _rows(adata, mask_obs: Field | None) -> np.ndarray:
    rows = np.ones(adata.n_obs, bool) if mask_obs is None else mask(adata, mask_obs)
    if not rows.any():
        raise ValueError(f"mask_obs {list(mask_obs)} selects no rows to fit on")  # type: ignore[arg-type]
    return rows


@step(
    "add_pca",
    inputs={"adata": anndata(reads=["use", "mask_var", "mask_obs"])},
    outputs={"adata": anndata(writes=["out", ["varm", "{out[1]}"], ["uns", "{out[1]}"]])},
)
def add_pca(
    adata, *, use: Field, out: Field, n_comps: int = 50, mask_var: Field | None = None, mask_obs: Field | None = None
) -> None:
    """Fit PCA on selected rows and project all rows.

    PCA of ``use`` over the ``mask_var`` columns, fitted on the ``mask_obs`` rows. Writes the projection to ``out``
    (an obsm field), the loadings to ``varm`` (zero outside ``mask_var``) and the mean and explained variance ratio to
    ``uns``.
    """
    x, rows = _dense(adata, use), _rows(adata, mask_obs)
    cols = np.ones(x.shape[1], bool) if mask_var is None else mask(adata, mask_var)
    x = x[:, cols]
    mean = x[rows].mean(0)
    _, s, vt = np.linalg.svd(x[rows] - mean, full_matrices=False)
    n = min(n_comps, len(s))
    loadings = np.zeros((cols.size, n))
    loadings[cols] = vt[:n].T
    full_mean = np.zeros(cols.size)
    full_mean[cols] = mean
    variance = s**2
    put(adata, out, ((x - mean) @ vt[:n].T).astype(np.float32))
    put(adata, ("varm", out[1]), loadings)
    put(adata, ("uns", out[1]), {"mean": full_mean, "variance_ratio": variance[:n] / variance.sum()})


@step(
    "add_zscore",
    inputs={"adata": anndata(reads=["use", "mask_obs"])},
    outputs={"adata": anndata(writes=["out", ["uns", "{out[1]}"]])},
)
def add_zscore(adata, *, use: Field, out: Field, mask_obs: Field | None = None, epsilon: float = 1e-8) -> None:
    """``(x - mean) / std`` per column, mean and std from the ``mask_obs`` rows; ``uns`` keeps them."""
    x, rows = _dense(adata, use), _rows(adata, mask_obs)
    mean, std = x[rows].mean(0), x[rows].std(0) + epsilon
    put(adata, out, ((x - mean) / std).astype(np.float32))
    put(adata, ("uns", out[1]), {"mean": mean, "std": std})


@step(
    "add_whitening",
    inputs={"adata": anndata(reads=["use", "mask_obs"])},
    outputs={"adata": anndata(writes=["out", ["uns", "{out[1]}"]])},
)
def add_whitening(
    adata, *, use: Field, out: Field, method: str = "zca", mask_obs: Field | None = None, epsilon: float = 1e-8
) -> None:
    """Whiten columns using the fitted covariance.

    Decorrelated columns with unit variance, from the ``mask_obs`` rows' covariance: ``zca``, ``pca`` or
    ``cholesky``. ``uns`` keeps the method, mean, matrix ``W`` (``(x - mean) @ W``) and its inverse.
    """
    x, rows = _dense(adata, use), _rows(adata, mask_obs)
    mean = x[rows].mean(0)
    cov = np.cov(x[rows] - mean, rowvar=False) + epsilon * np.eye(x.shape[1])
    if method in ("zca", "pca"):
        vals, vecs = np.linalg.eigh(cov)
        w = vecs / np.sqrt(vals)
        w = w @ vecs.T if method == "zca" else w
    elif method == "cholesky":
        w = np.linalg.inv(np.linalg.cholesky(cov)).T
    else:
        raise ValueError(f"method is zca, pca or cholesky, not {method!r}")
    put(adata, out, ((x - mean) @ w).astype(np.float32))
    put(adata, ("uns", out[1]), {"method": method, "mean": mean, "matrix": w, "inverse": np.linalg.inv(w)})
