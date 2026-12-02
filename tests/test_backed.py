"""Backed reads: a step declared ``backed`` is handed arrays still on disk and streams them, so memory stays bounded."""

import tracemalloc

import anndata as ad
import numpy as np
import pytest
import scipy.sparse as sp
import zarr

from annchain import Plan, PlanStep, View, X, anndata, run_step, step
from annchain.steps import add_mask, add_pca


@pytest.mark.parametrize("sparse", [False, True])
def test_streamed_pca_is_the_exact_pca(adata, base, tmp_path, sparse):
    if not sparse:
        dense = ad.read_zarr(base)
        dense.X = dense.X.toarray()
        dense.write_zarr(base := tmp_path / "dense.zarr")
    a = ad.read_zarr(base)
    add_mask(a, use=["obs", "drug"], values=[f"d{i}" for i in range(6)], out=["obs", "fit"])
    a.write_zarr(both := tmp_path / "both.zarr")
    params = {"use": X, "mask_var": ["var", "shared"], "mask_obs": ["obs", "fit"], "out": ["obsm", "pca"], "n_comps": 3}
    add_pca(exact := ad.read_zarr(both), **params)  # in memory
    run_step("add_pca", {"adata": both}, {"adata": tmp_path / "s.zarr"}, {**params, "chunk_size": 7})  # on disk
    streamed = View(both, [tmp_path / "s.zarr"]).read([["obsm", "pca"], ["varm", "pca"], ["uns", "pca"]])
    np.testing.assert_allclose(np.abs(streamed.varm["pca"]), np.abs(exact.varm["pca"]), atol=1e-6)
    np.testing.assert_allclose(np.abs(streamed.obsm["pca"]), np.abs(exact.obsm["pca"]), atol=1e-4)
    np.testing.assert_allclose(streamed.uns["pca"]["variance_ratio"], exact.uns["pca"]["variance_ratio"], rtol=1e-6)
    np.testing.assert_allclose(streamed.uns["pca"]["mean"], exact.uns["pca"]["mean"], rtol=1e-6)


seen: list[str] = []


@step(
    "peek_x",
    inputs={"adata": anndata(reads=[["layers", None]], backed=True)},
    outputs={"adata": anndata(writes=["out"])},
)
def peek_x(adata, *, out):
    seen.append("on disk" if isinstance(adata.X, ad.abc.CSRDataset) else type(adata.X).__name__)
    adata.obs[out[1]] = 1


def test_a_field_only_backed_steps_read_stays_on_disk(base, tmp_path, monkeypatch):
    reads = []
    original = View.read
    monkeypatch.setattr(
        View,
        "read",
        lambda self, fields="*", backed=False: (
            reads.append((list(fields), backed)) or original(self, fields, backed=backed)
        ),
    )
    seen.clear()
    Plan({"a": str(base)}, [PlanStep("peek_x", inputs={"adata": "a"}, out=["obs", "p"])]).run()
    assert reads == [([], False), ([("layers", None)], True)]  # nothing loaded; X opened on disk
    assert seen == ["on disk"]


def test_a_field_any_eager_step_reads_is_loaded(base, monkeypatch):
    seen.clear()
    steps = [
        PlanStep("peek_x", inputs={"adata": "a"}, out=["obs", "p"]),
        PlanStep("add_normalized", inputs={"adata": "a"}, use=X, out=["layers", "n"]),  # reads X in memory
    ]
    Plan({"a": str(base)}, steps).run()
    assert seen == ["csr_matrix"]


def test_a_single_backed_step_is_handed_the_array_on_disk(base, tmp_path):
    seen.clear()
    run_step("peek_x", {"adata": base}, {"adata": tmp_path / "p.zarr"}, {"out": ["obs", "p"]})
    assert seen == ["on disk"]


def test_streamed_pca_memory_is_bounded_by_the_chunk_not_the_data(tmp_path):
    rng = np.random.default_rng(0)
    n, k = 20_000, 256
    a = ad.AnnData(rng.standard_normal((n, k)))  # 41 MB of float64; the names, which any AnnData holds, are ~2 MB
    a.obs_names, a.var_names = [f"c{i}" for i in range(n)], [f"g{i}" for i in range(k)]
    a.write_zarr(base := tmp_path / "big.zarr", chunks=(1_000, k))  # small row chunks: what a streamed store has
    x = zarr.open_group(base, mode="r")["X"]
    assert x.chunks[0] == 1_000
    tracemalloc.start()
    run_step(
        "add_pca", {"adata": base}, {"adata": tmp_path / "p.zarr"}, {"use": X, "out": ["obsm", "pca"], "n_comps": 2}
    )
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert peak < x.nbytes / 3, f"peak {peak / 1e6:.1f} MB for {x.nbytes / 1e6:.1f} MB of X"
    assert not sp.issparse(View(base, [tmp_path / "p.zarr"]).read([["obsm", "pca"]]).obsm["pca"])
