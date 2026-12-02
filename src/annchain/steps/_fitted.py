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
    inputs={"adata": anndata(reads=["use", "mask_var", "mask_obs"], backed=True)},
    outputs={"adata": anndata(writes=["out", ["varm", "{out[1]}"], ["uns", "{out[1]}"]])},
)
def add_pca(
    adata,
    *,
    use: Field,
    out: Field,
    n_comps: int = 50,
    mask_var: Field | None = None,
    mask_obs: Field | None = None,
    chunk_size: int | None = None,
) -> None:
    """Fit PCA on selected rows and project all rows.

    PCA of ``use`` over the ``mask_var`` columns, fitted on the ``mask_obs`` rows. Writes the projection to ``out``
    (an obsm field), the loadings to ``varm`` (zero outside ``mask_var``) and the mean and explained variance ratio to
    ``uns``. In memory it is an exact SVD; on disk (a backed read) it streams rows through the covariance of the
    ``mask_var`` columns, ``chunk_size`` at a time (default: the array's own row chunks), so memory is bounded by
    their number squared and one chunk, not by the rows. A chunk is what zarr decodes at once: a store meant to be
    streamed is written in small row chunks. Both give the same components, up to sign.
    """
    x, rows = get(adata, use), _rows(adata, mask_obs)
    cols = np.ones(x.shape[1], bool) if mask_var is None else mask(adata, mask_var)
    if isinstance(x, np.ndarray) or hasattr(x, "toarray"):  # in memory: exact SVD
        x = _dense(adata, use)[:, cols]
        mean = x[rows].mean(0)
        _, s, vt = np.linalg.svd(x[rows] - mean, full_matrices=False)
        n = min(n_comps, len(s))
        components, variance = vt[:n].T, s**2
        projection = (x - mean) @ components
    else:  # on disk: stream
        step = chunk_size or (x.chunks[0] if hasattr(x, "chunks") else 10_000)
        components, mean, variance, projection = _streamed_pca(x, rows, cols, n_comps, step)
        n = components.shape[1]
    loadings = np.zeros((cols.size, n))
    loadings[cols] = components
    full_mean = np.zeros(cols.size)
    full_mean[cols] = mean
    put(adata, out, projection.astype(np.float32))
    put(adata, ("varm", out[1]), loadings)
    put(adata, ("uns", out[1]), {"mean": full_mean, "variance_ratio": variance[:n] / variance.sum()})


def _chunks(x, cols: np.ndarray, chunk_size: int):
    for start in range(0, x.shape[0], chunk_size):
        block = x[start : start + chunk_size]
        block = block.toarray() if hasattr(block, "toarray") else np.asarray(block)
        yield start, np.asarray(block, dtype=np.float64)[:, cols]


def _streamed_pca(x, rows: np.ndarray, cols: np.ndarray, n_comps: int, chunk_size: int):
    """Two passes over ``x``: the fit rows' sum and cross-products, then every row's projection."""
    k, n = int(cols.sum()), int(rows.sum())
    total, cross = np.zeros(k), np.zeros((k, k))
    for start, block in _chunks(x, cols, chunk_size):
        fit = block[rows[start : start + len(block)]]
        total += fit.sum(0)
        cross += fit.T @ fit
    mean = total / n
    vals, vecs = np.linalg.eigh(cross - n * np.outer(mean, mean))  # n - 1 times the covariance, as s**2 is
    order = np.argsort(vals)[::-1]
    vals, vecs = np.clip(vals[order], 0, None), vecs[:, order]
    m = min(n_comps, k, n)
    components = vecs[:, :m]
    projection = np.empty((x.shape[0], m))
    for start, block in _chunks(x, cols, chunk_size):
        projection[start : start + len(block)] = (block - mean) @ components
    return components, mean, vals, projection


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
