"""Steps called directly on in-memory objects, as in a notebook: checked like in a chain, written in place."""

import numpy as np
import pytest
from annchain_scanpy import add_normalized, add_pca, add_zscore
from anndata.acc import A

from annchain import AnnDataPort, X, step
from annchain._fields import afield
from annchain.steps import add_split_labels, materialize, select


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
