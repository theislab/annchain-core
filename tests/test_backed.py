"""Lazy and on-disk input forms for steps."""

import tracemalloc

import anndata as ad
import dask
import dask.array as da
import numpy as np
import pytest
import scipy.sparse as sp
from annchain_scanpy import add_pca

from annchain import AnnDataPort, Plan, PlanStep, View, X, _io, open_view, register_implementation, run_step, step
from annchain.steps import add_mask
from annchain.types import CPU_ARRAYS, DASK_FORMS


@pytest.mark.parametrize("layout", ["csr", "csc", "dense_rows", "dense_tiles"])
def test_pca_in_memory_and_on_disk_is_the_exact_pca(base, tmp_path, layout):
    a = ad.read_zarr(base)
    add_mask(a, use=["obs", "drug"], values=[f"d{i}" for i in range(6)], out=["obs", "fit"])
    if layout == "csc":
        a.X = sp.csc_matrix(a.X)
    elif layout.startswith("dense"):
        a.X = a.X.toarray()
    a.write_zarr(
        both := tmp_path / "both.zarr",
        chunks=(7, a.n_vars) if layout == "dense_rows" else (50, 3) if layout == "dense_tiles" else None,
    )
    params = {"use": X, "mask_var": ["var", "shared"], "mask_obs": ["obs", "fit"], "out": ["obsm", "pca"], "n_comps": 3}
    add_pca(memory := ad.read_zarr(both), **params)
    run_step("scanpy:add_pca", {"adata": both}, {"adata": tmp_path / "s.zarr"}, params)  # on disk: a dask array
    disk = View(both, [tmp_path / "s.zarr"]).read([["obsm", "pca"], ["varm", "pca"], ["uns", "pca"]])
    x = (a.X.toarray() if sp.issparse(a.X) else np.asarray(a.X)).astype(np.float64)
    cols, rows = a.var["shared"].to_numpy(), a.obs["fit"].to_numpy()
    mean = x[rows][:, cols].mean(0)
    _, s, vt = np.linalg.svd(x[rows][:, cols] - mean, full_matrices=False)  # the exact PCA
    results = [memory, disk]
    if layout in ("csr", "csc"):
        backed = open_view(both, (), X, ("obs", "fit"), ("var", "shared"))
        assert isinstance(backed.X, ad.abc.CSRDataset if layout == "csr" else ad.abc.CSCDataset)
        add_pca(backed, **params)
        results.append(backed)
    for got in results:
        np.testing.assert_allclose(np.abs(got.varm["pca"][cols]), np.abs(vt[:3].T), atol=1e-8)
        np.testing.assert_allclose(
            np.abs(got.obsm["pca"]), np.abs((x[:, cols] - mean) @ vt[:3].T), rtol=1e-5, atol=1e-5
        )
        np.testing.assert_allclose(got.uns["pca"]["variance_ratio"], s[:3] ** 2 / (s**2).sum(), rtol=1e-8)
        np.testing.assert_allclose(got.uns["pca"]["mean"][cols], mean, rtol=1e-8)


seen: list[str] = []


@step(
    "tests:peek_x",
    inputs={"adata": AnnDataPort(reads=[["layers", None]])},
    outputs={"adata": AnnDataPort(writes=["out"])},
    impl="test",
)
def peek_x(adata, *, out):
    seen.append("on disk" if isinstance(adata.X, da.Array) else type(adata.X).__name__)
    adata.obs[out[1]] = 1


register_implementation(peek_x, accepts={"adata": {("layers", None): CPU_ARRAYS + DASK_FORMS}})


def test_a_field_only_backed_steps_read_stays_on_disk(base, monkeypatch):
    read = _io._read

    def reject_eager_x(elem):
        assert elem.path != "X"
        return read(elem)

    monkeypatch.setattr(_io, "_read", reject_eager_x)
    seen.clear()
    Plan({"a": str(base)}, [PlanStep("tests:peek_x", inputs={"adata": "a"}, out=["obs", "p"])]).run()
    assert seen == ["on disk"]


def test_a_field_any_eager_step_requires_is_loaded(base):
    seen.clear()
    steps = [
        PlanStep("tests:peek_x", inputs={"adata": "a"}, out=["obs", "p"]),
        PlanStep("scanpy:add_normalized", inputs={"adata": "a"}, use=X, out=["layers", "n"]),  # reads X in memory
    ]
    Plan({"a": str(base)}, steps).run()
    assert seen == ["csr_matrix"]


def test_a_single_backed_step_is_handed_the_array_on_disk(base, tmp_path):
    seen.clear()
    run_step("tests:peek_x", {"adata": base}, {"adata": tmp_path / "p.zarr"}, {"out": ["obs", "p"]})
    assert seen == ["on disk"]


def test_streamed_pca_memory_is_bounded_by_the_chunk_not_the_data(tmp_path):
    def peak(n: int) -> int:  # peak memory of a PCA of n rows on disk, in chunks of 1,000 rows
        a = ad.AnnData(np.random.default_rng(0).standard_normal((n, 256)))
        a.obs_names, a.var_names = [f"c{i}" for i in range(n)], [f"g{i}" for i in range(256)]
        a.write_zarr(base := tmp_path / f"{n}.zarr", chunks=(1_000, 256))
        tracemalloc.start()
        with dask.config.set(
            {"scheduler": "threads", "num_workers": 2, "array.chunk-size": "1MiB"}
        ):  # a chunk per worker
            run_step(
                "scanpy:add_pca",
                {"adata": base},
                {"adata": tmp_path / f"{n}.p.zarr"},
                {"use": X, "out": ["obsm", "pca"], "n_comps": 2},
            )
        _, top = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        return top

    small, large = peak(10_000), peak(40_000)  # 20 MB and 82 MB of X
    # what grows with the rows is their names and the projection, not X: far less than the data added
    assert large - small < 30_000 * 256 * 8 / 4, f"{small / 1e6:.1f} MB for 10,000 rows, {large / 1e6:.1f} for 40,000"
    base = tmp_path / "40000.zarr"
    assert not sp.issparse(View(base, [tmp_path / "40000.p.zarr"]).read([["obsm", "pca"]]).obsm["pca"])
