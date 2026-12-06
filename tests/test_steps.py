"""Steps called directly on in-memory objects, as in a notebook: checked like in a chain, written in place."""

import numpy as np
import pytest
from anndata.acc import A

from annchain import AnnDataPort, X, step
from annchain._fields import afield
from annchain.steps import (
    add_mask,
    add_normalized,
    add_pca,
    add_split_labels,
    add_whitening,
    add_zscore,
    materialize,
    select,
)


def test_fields_are_acc_json_lists():
    assert afield(["layers", None]) == afield(A.X) == ("layers", None)
    assert afield(["obsm", "pca"]) == afield(A.obsm["pca"]) == afield(A.obsm["pca"][:, 0])
    with pytest.raises(TypeError, match="JSON lists"):
        afield("obsm.pca")
    for bad in (["obsm"], ["obsm", ""], ["foo", "bar"], ["obs", None]):
        with pytest.raises(ValueError):
            afield(bad)


def test_split_labels_hold_out_whole_groups(adata):
    add_split_labels(adata, group_by=["drug"], shared={"drug": "control"}, out=["obs", "split"], seed=1)
    per_drug = adata.obs.groupby("drug", observed=True)["split"].agg(lambda s: set(s.astype(str)))
    assert all(len(labels) == 1 for labels in per_drug)
    assert per_drug["control"] == {"all"}
    assert sorted(label for (label,) in per_drug.drop("control")) == ["test", "test"] + ["train"] * 7 + ["val"]


def fitted(adata):
    add_split_labels(adata, group_by=["drug"], shared={"drug": "control"}, out=["obs", "split"], seed=1)
    add_mask(adata, use=["obs", "split"], values=["train", "all"], out=["obs", "is_fit"])
    add_pca(adata, use=X, mask_var=["var", "shared"], mask_obs=["obs", "is_fit"], out=["obsm", "pca"], n_comps=3)
    add_zscore(adata, use=["obsm", "pca"], mask_obs=["obs", "is_fit"], out=["obsm", "pca_z"])
    add_whitening(adata, use=["obsm", "pca_z"], mask_obs=["obs", "is_fit"], out=["obsm", "state"])
    return adata


def test_fitted_steps_fit_on_mask_rows_only(adata, make):
    a = fitted(adata)
    fit = a.obs["is_fit"].to_numpy()
    assert (a.varm["pca"][~a.var["shared"].to_numpy()] == 0).all()
    np.testing.assert_allclose(a.obsm["pca_z"][fit].mean(0), 0, atol=1e-5)
    np.testing.assert_allclose(np.cov(a.obsm["state"][fit], rowvar=False), np.eye(3), atol=1e-3)

    # held-out rows changed, differently per column: nothing fitted may move
    changed = make()
    x = changed.X.toarray()
    x[~fit] = x[~fit] * np.arange(1, 7) * 10 + 100
    changed.X = x
    b = fitted(changed)
    np.testing.assert_allclose(b.uns["pca"]["mean"], a.uns["pca"]["mean"], rtol=1e-5)
    np.testing.assert_allclose(np.abs(b.varm["pca"]), np.abs(a.varm["pca"]), atol=1e-8)
    np.testing.assert_allclose(b.uns["pca_z"]["std"], a.uns["pca_z"]["std"], rtol=1e-4)
    np.testing.assert_allclose(np.abs(b.uns["state"]["matrix"]), np.abs(a.uns["state"]["matrix"]), rtol=1e-3, atol=1e-5)


def test_fitted_values(adata):
    rng = np.random.default_rng(1)
    adata.obs["fit"] = rng.random(adata.n_obs) < 0.5
    x = adata.X.toarray().astype(np.float64)
    add_pca(adata, use=X, mask_obs=["obs", "fit"], out=["obsm", "pca"], n_comps=6)
    rows = adata.obs["fit"].to_numpy()
    mean = x[rows].mean(0)
    np.testing.assert_allclose(adata.uns["pca"]["mean"], mean)
    np.testing.assert_allclose(adata.obsm["pca"], (x - mean) @ adata.varm["pca"], rtol=1e-4, atol=1e-4)  # centred
    np.testing.assert_allclose(adata.uns["pca"]["variance_ratio"].sum(), 1, rtol=1e-6)  # all 6 components
    add_zscore(adata, use=X, mask_obs=["obs", "fit"], out=["layers", "z"])
    np.testing.assert_allclose(adata.uns["z"]["std"], x[rows].std(0) + 1e-8)
    np.testing.assert_allclose(adata.layers["z"], (x - mean) / (x[rows].std(0) + 1e-8), rtol=1e-5, atol=1e-5)


def test_normalized_values(adata):
    x = adata.X.toarray().astype(np.float64)
    add_normalized(adata, use=X, out=["layers", "lognorm"], target_sum=100)
    expected = np.log1p(x / x.sum(1, keepdims=True) * 100)
    np.testing.assert_allclose(adata.layers["lognorm"].toarray(), expected, rtol=1e-5)
    add_normalized(adata, use=X, out=["layers", "norm"], log1p=False)
    np.testing.assert_allclose(adata.layers["norm"].toarray().sum(1), 1e4, rtol=1e-5)


def test_direct_calls_are_checked(adata):
    with pytest.raises(KeyError, match=r'lacks .*"obsm", "pca"'):
        add_zscore(adata, use=["obsm", "pca"], out=["obsm", "z"])
    add_normalized(adata, use=X, out=["layers", "lognorm"])
    with pytest.raises(ValueError, match="overwrite"):
        add_normalized(adata, use=X, out=["layers", "lognorm"])
    with pytest.raises(TypeError, match=r"takes no parameter \['n_comp'\]"):
        add_pca(adata, use=X, out=["obsm", "pca"], n_comp=3)
    with pytest.raises(TypeError, match="JSON lists"):
        add_pca(adata, use="X", out=["obsm", "pca"])


@step(
    "tests:sloppy",
    inputs={"adata": AnnDataPort(reads=["use"])},
    outputs={"adata": AnnDataPort(writes=["out"])},
    impl="test",
)
def sloppy(adata, *, use, out):
    adata.obsm["extra"] = np.zeros((adata.n_obs, 1))


@step(
    "tests:lazy",
    inputs={"adata": AnnDataPort(reads=["use"])},
    outputs={"adata": AnnDataPort(writes=["out"])},
    impl="test",
)
def lazy(adata, *, use, out):
    pass


@step(
    "tests:peek", inputs={"adata": AnnDataPort(reads=[])}, outputs={"adata": AnnDataPort(writes=["out"])}, impl="test"
)
def peek(adata, *, out):
    adata.obs[out[1]] = adata.X is None  # the step only sees what it declared


def test_engine_refuses_undeclared_and_missing_writes(adata):
    with pytest.raises(
        ValueError, match=r'undeclared \[.\["obsm", "extra"\].\].*did not write \[.\["obsm", "out"\].\]'
    ):
        sloppy(adata, use=X, out=["obsm", "out"])
    with pytest.raises(ValueError, match=r'did not write \[.\["obsm", "out"\].\]'):
        lazy(adata, use=X, out=["obsm", "out"])
    peek(adata, out=["obs", "saw_nothing"])
    assert adata.obs["saw_nothing"].all()


def test_decorator_checks_its_declaration():
    with pytest.raises(ValueError, match="namespaced name"):
        step("bad", inputs={}, impl="test")
    with pytest.raises(TypeError, match="parameters before"):
        step("tests:bad", inputs={"a": AnnDataPort()}, impl="test")(lambda b, *, x: None)
    with pytest.raises(TypeError, match="is AnnDataPort\\(fields"):
        step("tests:bad2", inputs={"a": AnnDataPort()}, outputs={"new": AnnDataPort(writes=["x"])}, impl="test")(
            lambda a, *, x: None
        )


def test_select_by_names_reorders_and_renames(adata):
    out = select(adata, axis="var", names=["m3", "m0", "m1"], rename={"m0": "CD41"})
    assert list(out.var_names) == ["m3", "CD41", "m1"]
    assert adata.n_vars == 6  # the input is untouched
    np.testing.assert_array_equal(out.X.toarray()[:, 1], adata.X.toarray()[:, 0])
    assert list(select(adata, axis="var", mask=["var", "shared"]).var_names) == ["m0", "m1", "m3", "m5"]
    with pytest.raises(KeyError, match="not selected"):
        select(adata, axis="var", names=["m0"], rename={"m1": "x"})
    with pytest.raises(ValueError, match="repeat"):
        select(adata, axis="var", names=["m0", "m1"], rename={"m0": "m1"})
    assert materialize(adata).n_obs == adata.n_obs
