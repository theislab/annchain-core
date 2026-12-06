"""Every check the engine and the planner make, each with a case that trips it."""

import json
from importlib.metadata import EntryPoint

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from annchain_scanpy import add_whitening, add_zscore
from anndata.acc import A

import annchain._step
from annchain import AnnDataPort, DataFramePort, Plan, PlanError, PlanStep, View, X, run_step, step
from annchain._cli import main
from annchain.steps import add_mask, add_split_labels
from annchain.steps._labels import assign


@step(
    "tests:zero_x",
    inputs={"adata": AnnDataPort(reads=["use"])},
    outputs={"adata": AnnDataPort(writes=["out"])},
    impl="test",
)
def zero_x(adata, *, use, out):
    adata.X.data[:] = 0  # changes what it reads, in place
    adata.obs[out[1]] = 1


@step(
    "tests:rename_obs",
    inputs={"adata": AnnDataPort(reads=[])},
    outputs={"adata": AnnDataPort(writes=["out"])},
    impl="test",
)
def rename_obs(adata, *, out):
    adata.obs_names = [f"x{i}" for i in range(adata.n_obs)]
    adata.obs[out[1]] = 1


@step(
    "tests:wrong_kind",
    inputs={"adata": AnnDataPort(reads=[])},
    outputs={"table": DataFramePort(columns=[["n"]])},
    impl="test",
)
def wrong_kind(adata):
    return ad.AnnData(obs=pd.DataFrame({"n": [1]}, index=["r"]))


@step(
    "tests:wrong_columns",
    inputs={"adata": AnnDataPort(reads=[])},
    outputs={"table": DataFramePort(columns=[["n"]])},
    impl="test",
)
def wrong_columns(adata):
    return pd.DataFrame({"m": [1]})


def test_a_step_cannot_change_what_it_reads(adata):
    before = adata.X.sum()
    with pytest.raises(ValueError, match="read-only"):
        zero_x(adata, use=X, out=["obs", "z"])
    assert adata.X.sum() == before


def test_a_step_cannot_change_obs_or_var_names(adata):
    with pytest.raises(ValueError, match="changed the obs or var names"):
        rename_obs(adata, out=["obs", "r"])


def test_new_outputs_are_checked(adata):
    with pytest.raises(TypeError, match="output 'table' is a dataframe, got AnnData"):
        wrong_kind(adata)
    with pytest.raises(ValueError, match=r'has .*"m".* undeclared, lacks .*"n"'):
        wrong_columns(adata)


def test_direct_calls_take_inputs_by_position_or_name(adata):
    add_mask(adata=adata, use=["obs", "drug"], values=["d0"], out=["obs", "is_d0"])
    assert adata.obs["is_d0"].sum() == 20
    with pytest.raises(TypeError, match="positionally, got 2 arguments"):
        add_mask(adata, "junk", use=["obs", "drug"], values=["d0"], out=["obs", "m"])
    with pytest.raises(TypeError, match="input 'adata' is a anndata, got DataFrame"):
        add_mask(adata.obs, use=["obs", "drug"], values=["d0"], out=["obs", "m"])


def test_masks_are_boolean_and_values_are_categories(adata):
    add_split_labels(adata, group_by=["drug"], out=["obs", "split"], seed=0)  # no "all" rows, "all" still a category
    add_mask(adata, use=["obs", "split"], values=["train", "all"], out=["obs", "is_fit"])
    with pytest.raises(ValueError, match=r"has no value \['nope'\]"):
        add_mask(adata, use=["obs", "split"], values=["nope"], out=["obs", "m"])
    with pytest.raises(TypeError, match="is a mask, so boolean"):
        add_zscore(adata, use=X, mask_obs=["obs", "split"], out=["layers", "z"])
    with pytest.raises(ValueError, match="give group_by"):
        add_split_labels(adata, test=["d0"], out=["obs", "s2"])


def test_named_groups_go_to_test_and_val():
    table = assign(["a", "b", "c", "d"], test=["a"], val=["b"])
    assert table == {"a": "test", "b": "val", "c": "train", "d": "train"}


@pytest.mark.parametrize("method", ["zca", "pca", "cholesky"])
def test_whitening_methods(adata, method):
    adata.obsm["state"] = np.random.default_rng(0).multivariate_normal(
        [0, 0, 0], [[4, 2, 0], [2, 3, 1], [0, 1, 2]], 220
    )
    add_whitening(adata, use=["obsm", "state"], out=["obsm", "white"], method=method)
    np.testing.assert_allclose(np.cov(adata.obsm["white"], rowvar=False), np.eye(3), atol=1e-5)
    w = adata.uns["white"]["matrix"]
    np.testing.assert_allclose(w @ adata.uns["white"]["inverse"], np.eye(3), atol=1e-8)
    if method == "zca":
        np.testing.assert_allclose(w, w.T, atol=1e-10)  # symmetric
    elif method == "cholesky":
        np.testing.assert_allclose(w, np.triu(w), atol=1e-12)  # triangular
    else:
        assert not np.allclose(w, w.T)  # rotated onto the principal axes, not back


def test_steps_register_once_and_a_rerun_cell_replaces_itself():
    def f(adata, *, out): ...

    f.__module__, f.__qualname__ = "nb", "f"
    step("tests:nb_step", inputs={"adata": AnnDataPort()}, outputs={"adata": AnnDataPort(writes=["out"])}, impl="test")(
        f
    )
    step("tests:nb_step", inputs={"adata": AnnDataPort()}, outputs={"adata": AnnDataPort(writes=["out"])}, impl="test")(
        f
    )  # the cell again

    def g(adata, *, out): ...

    with pytest.raises(ValueError, match="already registered by nb.f"):
        step(
            "tests:nb_step",
            inputs={"adata": AnnDataPort()},
            outputs={"adata": AnnDataPort(writes=["out"])},
            impl="test",
        )(g)


def test_installed_steps_include_entry_points(monkeypatch, capsys):
    def load():
        step(
            "tests:from_a_package",
            inputs={"adata": AnnDataPort()},
            outputs={"adata": AnnDataPort(writes=["out"])},
            impl="test",
        )(lambda adata, *, out: None)

    ep = EntryPoint("tests:from_a_package", "x:y", "annchain.steps")
    monkeypatch.setattr(EntryPoint, "load", lambda self: load())
    monkeypatch.setattr(annchain._step, "entry_points", lambda group, **kwargs: [ep])
    main(["list"])
    assert "tests:from_a_package" in capsys.readouterr().out.split()


def test_run_step_refuses_to_overwrite_a_field_it_does_not_read(base, tmp_path):
    with pytest.raises(ValueError, match="would overwrite"):
        run_step("annchain:add_split_labels", {"adata": base}, {"adata": tmp_path / "s.zarr"}, {"out": ["obs", "drug"]})
    assert not (tmp_path / "s.zarr").exists()


def test_a_field_lives_in_one_store(base, tmp_path):
    for name in ("a", "b"):  # the same field written twice, each for the same base
        run_step(
            "annchain:add_mask",
            {"adata": base},
            {"adata": tmp_path / f"{name}.zarr"},
            {"use": ["obs", "drug"], "values": ["d0"], "out": ["obs", "m"]},
        )
    with pytest.raises(ValueError, match="is in both"):
        View(base, [tmp_path / "a.zarr", tmp_path / "b.zarr"])


def test_planner_checks_step_inputs_and_outputs(base):
    steps = [
        PlanStep(
            "annchain:add_mask",
            inputs={"adata": "hid", "other": "hid"},
            use=["obs", "drug"],
            values=["d0"],
            out=["obs", "m"],
        ),
        PlanStep("annchain:select", inputs={"adata": "hid"}, outputs={"nope": "x"}, axis="var", names=["m0"]),
    ]
    with pytest.raises(PlanError) as e:
        Plan({"hid": str(base)}, steps).check()
    assert "has no inputs ['other']" in str(e.value) and "has no new outputs ['nope']" in str(e.value)


def test_chains_with_session_steps_or_in_memory_inputs_do_not_export(adata, base, tmp_path):
    def f(adata, *, out):
        adata.obs[out[1]] = 1

    f.__module__ = "__main__"
    s = step(
        "tests:session_step",
        inputs={"adata": AnnDataPort()},
        outputs={"adata": AnnDataPort(writes=["out"])},
        impl="test",
    )(f)
    with pytest.raises(ValueError, match="defined in __main__"):
        Plan({"hid": str(base)}, [PlanStep(s, inputs={"adata": "hid"}, out=["obs", "x"])]).to_yaml(tmp_path / "c.yml")
    with pytest.raises(ValueError, match="in-memory AnnData"):
        Plan({"hid": adata}, []).to_yaml(tmp_path / "c.yml")


def test_yaml_holds_acc_refs_as_lists_and_paths_relative_to_itself(base, tmp_path):
    plan = Plan(
        {"hid": str(base)},
        [PlanStep("scanpy:add_normalized", inputs={"adata": "hid"}, use=A.X, out=A.layers["n"])],
        write={"hid": str(tmp_path / "out.zarr")},
    )
    (tmp_path / "sub").mkdir()
    plan.to_yaml(tmp_path / "sub" / "chain.yml")
    text = (tmp_path / "sub" / "chain.yml").read_text()
    assert "../data.zarr" in text and "- layers\n  - null" in text
    loaded = Plan.load(tmp_path / "sub" / "chain.yml")
    assert loaded.inputs["hid"] == str(tmp_path / "sub" / "../data.zarr")
    loaded.run()
    assert (tmp_path / "out.zarr").exists()


def test_cli_decl_check_and_chain_file_with_overrides(base, tmp_path, capsys):
    main(["decl", "scanpy:add_pca", "--set", "use=[layers, null]", "--set", "out=[obsm, pca]"])
    assert json.loads(capsys.readouterr().out)["writes"]["adata"] == [["obsm", "pca"], ["varm", "pca"], ["uns", "pca"]]
    Plan(
        {"adata": str(tmp_path / "elsewhere.zarr")},
        [PlanStep("scanpy:add_normalized", inputs={"adata": "adata"}, use=X, out=["layers", "n"])],
        write={"adata": str(tmp_path / "not_here.zarr")},
    ).to_dict()  # paths need not exist to be written down
    (tmp_path / "chain.yml").write_text(
        "inputs: {adata: missing.zarr}\nsteps:\n  - {step: scanpy:add_normalized, inputs: {adata: adata}, use: [layers, null], out: [layers, n]}\n"
    )
    main(
        [
            "chain",
            "-f",
            str(tmp_path / "chain.yml"),
            "--input",
            f"adata={base}",
            "--write",
            f"adata={tmp_path / 'o.zarr'}",
        ]
    )
    assert View(base, [tmp_path / "o.zarr"]).read([["layers", "n"]]).layers["n"].shape == (220, 6)
    (tmp_path / "ok.yml").write_text(
        f"inputs: {{adata: {base}}}\n" + (tmp_path / "chain.yml").read_text().split("\n", 1)[1]
    )
    capsys.readouterr()
    main(["check", str(tmp_path / "ok.yml")])
    assert json.loads(capsys.readouterr().out)["writes"] == {"adata": [["layers", "n"]]}
