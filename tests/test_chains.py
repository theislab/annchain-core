"""Chains on stores: checked as a whole, run in memory, written as small output stores next to an untouched base."""

import anndata as ad
import pandas as pd
import pytest
import zarr
from anndata.acc import A

from annchain import AnnDataPort, DataFramePort, Plan, PlanError, PlanStep, View, X, open_view, step
from annchain._cli import main
from annchain._io import write_dataframe


def prep_steps(name="hid"):
    return [
        PlanStep(
            "annchain:add_split_labels",
            inputs={"adata": name},
            group_by=["drug"],
            shared={"drug": "control"},
            out=["obs", "split"],
            seed=1,
        ),
        PlanStep(
            "annchain:add_mask",
            inputs={"adata": name},
            use=["obs", "split"],
            values=["train", "all"],
            out=["obs", "is_fit"],
        ),
        PlanStep("scanpy:add_normalized", inputs={"adata": name}, use=X, out=["layers", "lognorm"]),
        PlanStep(
            "scanpy:add_pca",
            inputs={"adata": name},
            use=["layers", "lognorm"],
            mask_obs=["obs", "is_fit"],
            out=["obsm", "pca"],
            n_comps=3,
        ),
    ]


def files(path):
    return sorted(p.relative_to(path) for p in path.rglob("*"))


def test_chain_writes_only_new_fields_next_to_an_untouched_base(base, tmp_path):
    before = files(base)
    Plan({"hid": str(base)}, prep_steps(), write={"hid": tmp_path / "hid.prep.zarr"}).run()
    assert files(base) == before
    meta = zarr.open_group(tmp_path / "hid.prep.zarr").attrs["annchain"]
    assert meta["fields"] == [
        ["layers", "lognorm"],
        ["obs", "is_fit"],
        ["obs", "split"],
        ["obsm", "pca"],
        ["uns", "pca"],
        ["varm", "pca"],
    ]
    assert meta["step"]["plan"]["steps"][0]["step"] == "annchain:add_split_labels"  # the chain that made it
    view = View(base, [tmp_path / "hid.prep.zarr"])
    assert view.read([["obsm", "pca"]]).obsm["pca"].shape == (220, 3)
    assert ("layers", None) in view.fields and view.where[("layers", None)] == base


def test_planner_reports_every_problem_before_running(base, tmp_path):
    steps = [
        PlanStep(
            "scanpy:add_pca", inputs={"adata": "hid"}, use=X, mask_obs=["obs", "is_fit"], out=["obsm", "pca"]
        ),  # no is_fit yet
        PlanStep("scanpy:add_normalized", inputs={"adata": "hid"}, use=X, out=["obs", "drug"]),  # overwrite
        PlanStep("scanpy:add_zscore", inputs={"adata": "hid"}, use=X, out=["obsm", "z"], epsilom=1),  # typo
        PlanStep(
            "scanpy:add_pca", inputs={"adata": "hid"}, use=X, mask_obs=["var", "shared"], out=["obsm", "p2"]
        ),  # wrong axis
        PlanStep("scanpy:add_pca", inputs={"adata": "nope"}, use=X, out=["obsm", "p3"]),  # no such object
        PlanStep("annchain:add_mask", inputs={}, use=["obs", "drug"], values=["d0"], out=["obs", "m"]),  # unbound
    ]
    with pytest.raises(PlanError) as e:
        Plan({"hid": str(base)}, steps, write={"ghost": tmp_path / "g.zarr"}).run()
    lines = str(e.value).splitlines()
    assert len(lines) == 7
    assert 'step 1 (scanpy:add_pca): reads [\'["obs", "is_fit"]\']' in lines[0]
    assert "would overwrite" in lines[1] and "epsilom" in lines[2] and "mask_obs is a obs field" in lines[3]
    assert "no object 'nope'" in lines[4] and "not bound" in lines[5] and "no object 'ghost'" in lines[6]
    assert not (tmp_path / "g.zarr").exists()


def test_chain_reads_only_what_its_steps_read(base, tmp_path, monkeypatch):
    read = []
    original = View._read
    monkeypatch.setattr(View, "_read", lambda self, fields, **kw: read.append(fields) or original(self, fields, **kw))
    Plan({"hid": str(base)}, prep_steps()).run()
    assert read == [[("layers", None), ("obs", "drug")]]  # not lognorm, split or is_fit: steps make those


def test_chain_yaml_round_trip_and_relative_paths(base, tmp_path):
    Plan({"hid": str(base)}, prep_steps(), write={"hid": str(tmp_path / "out.zarr")}).to_yaml(tmp_path / "chain.yml")
    text = (tmp_path / "chain.yml").read_text()
    assert "mask_obs:\n  - obs\n  - is_fit" in text
    Plan.load(tmp_path / "chain.yml").run()
    assert (tmp_path / "out.zarr").exists()


@step(
    "tests:count_by",
    inputs={"adata": AnnDataPort(reads=[lambda p: [["obs", p["by"]]]])},
    outputs={"counts": DataFramePort(columns=[lambda p: [[p["by"]], ["n"]]])},
    impl="test",
)
def count_by(adata, *, by: str) -> pd.DataFrame:
    vc = adata.obs[by].astype(str).value_counts()
    return pd.DataFrame({by: vc.index.to_numpy(), "n": vc.to_numpy()}, index=vc.index.astype(str))


@step(
    "tests:total",
    inputs={"table": DataFramePort(reads=[["n"]])},
    outputs={"total": DataFramePort(columns=[["n"]])},
    impl="test",
)
def total(table) -> pd.DataFrame:
    return pd.DataFrame({"n": [int(table["n"].sum())]}, index=["all"])


def test_dataframes_flow_between_steps_and_are_written_as_zarr(base, tmp_path):
    steps = [
        PlanStep("annchain:add_split_labels", inputs={"adata": "hid"}, out=["obs", "split"], seed=0),
        PlanStep(count_by, inputs={"adata": "hid"}, outputs={"counts": "per_split"}, by="split"),
        PlanStep(total, inputs={"table": "per_split"}),
    ]
    Plan(
        {"hid": str(base)}, steps, write={"per_split": tmp_path / "per_split.zarr", "total": tmp_path / "t.zarr"}
    ).run()
    assert ad.io.read_elem(zarr.open_group(tmp_path / "t.zarr"))["n"].tolist() == [220]
    assert set(ad.io.read_elem(zarr.open_group(tmp_path / "per_split.zarr"))["split"]) == {"train", "val", "test"}
    bad = [PlanStep(total, inputs={"table": "hid"})]
    with pytest.raises(PlanError, match="'hid' is a anndata, the step takes a dataframe"):
        Plan({"hid": str(base)}, bad).check()
    write_dataframe(tmp_path / "in.zarr", pd.DataFrame({"m": [1]}, index=["a"]))
    with pytest.raises(PlanError, match=r"reads \['\[\"n\"\]'\]"):
        Plan({"t": str(tmp_path / "in.zarr")}, [PlanStep(total, inputs={"table": "t"})]).check()


def test_select_makes_a_new_base_and_later_steps_use_it(base, tmp_path):
    steps = [
        PlanStep(
            "annchain:select",
            inputs={"adata": "hid"},
            outputs={"selected": "shared"},
            axis="var",
            names=["m3", "m0"],
            rename={"m0": "CD41"},
        ),
        PlanStep("scanpy:add_normalized", inputs={"adata": "shared"}, use=X, out=["layers", "lognorm"]),
    ]
    out = Plan({"hid": str(base)}, steps, write={"shared": tmp_path / "shared.zarr"}).run()
    assert list(out["shared"].var_names) == ["m3", "CD41"]
    written = ad.read_zarr(tmp_path / "shared.zarr")  # a new base: written whole
    assert list(written.var_names) == ["m3", "CD41"] and "lognorm" in written.layers


def test_open_view_leaves_arrays_on_disk(base, tmp_path):
    Plan({"hid": str(base)}, prep_steps(), write={"hid": tmp_path / "prep.zarr"}).run()
    a = open_view(base, [tmp_path / "prep.zarr"], A.X, ["obsm", "pca"], A.obs["split"], uns_keys=["pca"])
    assert isinstance(a.obsm["pca"], zarr.Array) and isinstance(a.X, ad.abc.CSRDataset)
    assert "mean" in a.uns["pca"] and list(a.obs.columns) == ["split"]


def test_outputs_belong_to_their_base(base, tmp_path):
    Plan({"hid": str(base)}, prep_steps(), write={"hid": tmp_path / "prep.zarr"}).run()
    ad.read_zarr(base)[:100].copy().write_zarr(tmp_path / "other.zarr")
    with pytest.raises(ValueError, match="another base"):
        View(tmp_path / "other.zarr", [tmp_path / "prep.zarr"])


def test_h5ad_base(base, tmp_path):
    ad.read_zarr(base).write_h5ad(h5 := tmp_path / "data.h5ad")
    Plan({"hid": str(h5)}, prep_steps(), write={"hid": tmp_path / "prep.zarr"}).run()
    assert open_view(h5, [tmp_path / "prep.zarr"], ["obsm", "pca"]).obsm["pca"].shape == (220, 3)


def test_cli_steps_inline_chain_check_and_fields(base, tmp_path, capsys):
    s, p = tmp_path / "split.zarr", tmp_path / "pca.zarr"
    main(
        [
            "run",
            "annchain:add_split_labels",
            "--input",
            "adata",
            str(base),
            "-o",
            f"adata={s}",
            "--set",
            "group_by=[drug]",
            "--set",
            "out=[obs, split]",
        ]
    )
    main(
        [
            "run",
            "annchain:add_mask",
            "--input",
            "adata",
            str(base),
            str(s),
            "-o",
            f"adata={tmp_path / 'm.zarr'}",
            "--set",
            "use=[obs, split]",
            "--set",
            "values=[train]",
            "--set",
            "out=[obs, is_fit]",
        ]
    )
    main(
        [
            "run",
            "scanpy:add_pca",
            "--input",
            "adata",
            str(base),
            str(s),
            str(tmp_path / "m.zarr"),
            "-o",
            f"adata={p}",
            "--set",
            "use=[layers, null]",
            "--set",
            "mask_obs=[obs, is_fit]",
            "--set",
            "out=[obsm, pca]",
            "--set",
            "n_comps=2",
        ]
    )
    main(["fields", str(base), str(s), str(tmp_path / "m.zarr"), str(p)])
    listed = capsys.readouterr().out
    assert f'["obsm", "pca"]\t{p}' in listed and f'["layers", null]\t{base}' in listed

    main(
        [
            "chain",
            "--input",
            f"hid={base}",
            "--write",
            f"hid={tmp_path / 'inline.zarr'}",
            "then",
            "scanpy:add_normalized",
            "adata=hid",
            "use=[layers, null]",
            "out=[layers, lognorm]",
            "then",
            "scanpy:add_pca",
            "adata=hid",
            "use=[layers, lognorm]",
            "out=[obsm, pca]",
            "n_comps=2",
        ]
    )
    assert zarr.open_group(tmp_path / "inline.zarr").attrs["annchain"]["fields"][0] == ["layers", "lognorm"]

    Plan(
        {"hid": str(base)},
        [PlanStep("scanpy:add_pca", inputs={"adata": "hid"}, use=X, mask_obs=["obs", "nope"], out=["obsm", "pca"])],
    ).to_yaml(bad := tmp_path / "bad.yml")
    with pytest.raises(SystemExit, match="the chain has problems"):
        main(["check", str(bad)])


def test_a_dataframe_step_gets_only_its_columns_and_can_be_called_directly(adata):
    counts = count_by(adata, by="drug")
    assert set(counts.columns) == {"drug", "n"} and counts["n"].sum() == adata.n_obs
    seen = []
    step(
        "tests:peek_table",
        inputs={"table": DataFramePort(reads=[["n"]])},
        outputs={"t": DataFramePort(columns=[["n"]])},
        impl="test",
    )(lambda table: seen.append(list(table.columns)) or table)
    from annchain import get_step

    get_step("tests:peek_table")(counts)
    assert seen == [["n"]]


def test_numpy_parameters_and_up_front_write_checks(base, tmp_path):
    import numpy as np

    (tmp_path / "taken.zarr").mkdir()
    steps = [PlanStep("scanpy:add_pca", inputs={"adata": "hid"}, use=X, out=["obsm", "pca"], n_comps=np.int64(2))]
    with pytest.raises(PlanError, match="taken.zarr exists"):
        Plan({"hid": str(base)}, steps, write={"hid": tmp_path / "taken.zarr"}).run()
    Plan({"hid": str(base)}, steps, write={"hid": tmp_path / "out.zarr"}).run()
    assert zarr.open_group(tmp_path / "out.zarr").attrs["annchain"]["step"]["plan"]["steps"][0]["n_comps"] == 2
    with pytest.raises(FileExistsError, match="written once"):
        from annchain import run_step

        run_step("annchain:select", {"adata": base}, {"selected": base}, {"axis": "var", "names": ["m0"]})
    assert ad.read_zarr(base).n_vars == 6


def test_select_masks_are_fields_checked_before_running(adata, base):
    from annchain_anndata import select

    assert list(select(adata, axis="var", mask=A.var["shared"]).var_names) == ["m0", "m1", "m3", "m5"]
    with pytest.raises(TypeError, match="JSON lists"):
        select(adata, axis="var", mask="var.shared")
    bad = [
        PlanStep("annchain:select", inputs={"adata": "hid"}, axis="var", mask=["var", "nope"]),
        PlanStep("annchain:select", inputs={"adata": "hid"}, axis="obs", mask=["var", "shared"]),
        PlanStep("annchain:add_split_labels", inputs={"adata": "hid"}, group_by="drug", out=["obs", "s"]),
    ]
    with pytest.raises(PlanError) as e:
        Plan({"hid": str(base)}, bad).check()
    lines = str(e.value).splitlines()
    assert "reads" in lines[0] and '"var", "nope"' in lines[0]
    assert "a mask for obs is a obs field" in lines[1] and "group_by is a list" in lines[2]


def test_cli_chain_input_can_be_a_view(base, tmp_path):
    Plan({"hid": str(base)}, prep_steps(), write={"hid": tmp_path / "prep.zarr"}).run()
    (tmp_path / "c.yml").write_text(
        "inputs: {hid: x.zarr}\nsteps:\n  - {step: scanpy:add_zscore, inputs: {adata: hid}, use: [obsm, pca], mask_obs: [obs, is_fit], out: [obsm, z]}\n"
    )
    main(
        [
            "chain",
            "-f",
            str(tmp_path / "c.yml"),
            "--input",
            f"hid=[{base}, {tmp_path / 'prep.zarr'}]",
            "--write",
            f"hid={tmp_path / 'z.zarr'}",
        ]
    )
    assert View(base, [tmp_path / "prep.zarr", tmp_path / "z.zarr"]).read([["obsm", "z"]]).obsm["z"].shape == (220, 3)


@pytest.mark.parametrize("suffix", [".zarr", ".h5ad"])
def test_materialize_refuses_raw(adata, tmp_path, suffix):
    from annchain_anndata import materialize

    from annchain import run_step

    adata.raw = adata.copy()
    with pytest.raises(ValueError, match=r"AnnData\.raw"):
        materialize(adata)

    base = tmp_path / f"base{suffix}"
    if suffix == ".zarr":
        adata.write_zarr(base)
    else:
        adata.write_h5ad(base)
    output = tmp_path / "materialized.zarr"
    step_spec = PlanStep("annchain:materialize", inputs={"adata": "cells"})
    for source in (adata, base):
        with pytest.raises(PlanError, match=r"AnnData\.raw"):
            Plan({"cells": source}, [step_spec], write={"materialized": output}).check()
    with pytest.raises(ValueError, match=r"AnnData\.raw"):
        run_step("annchain:materialize", {"adata": base}, {"materialized": output}, {})
    assert not output.exists()


def test_backed_named_embedding(adata, tmp_path):
    adata.obsm["named"] = adata.obs[["drug"]].copy()
    path = tmp_path / "panel.zarr"
    adata.write_zarr(path)
    view = View(path).read([["obsm", "named"]], backed=True)
    pd.testing.assert_frame_equal(view.obsm["named"], adata.obsm["named"])


def test_step_rejects_wrong_mask_axis(adata):
    from annchain_anndata import add_zscore

    with pytest.raises(ValueError, match="mask_obs is a obs field"):
        add_zscore(adata, use=X, out=["layers", "z"], mask_obs=["var", "shared"])


def test_two_outputs_cannot_share_a_name(adata):
    @step(
        "tests:test_two_tables",
        inputs={"a": AnnDataPort(reads=[])},
        outputs={"first": DataFramePort(columns=[]), "second": DataFramePort(columns=[])},
        impl="test",
    )
    def two_tables(a):
        return {"first": pd.DataFrame(), "second": pd.DataFrame()}

    s = PlanStep(two_tables, inputs={"a": "cells"}, outputs={"first": "second"})
    with pytest.raises(PlanError, match="multiple outputs bind"):
        Plan({"cells": adata}, [s]).run()


@pytest.mark.parametrize("axis", ["obs", "var"])
def test_sort_preserves_graphs_and_stable_ties(tmp_path, axis):
    import numpy as np
    from scipy.sparse import csr_matrix

    matrix = np.arange(25).reshape(5, 5)
    a = ad.AnnData(csr_matrix(matrix))
    frame = getattr(a, axis)
    frame["split"] = pd.Categorical(["b", "a", "a", "a", "b"], categories=["b", "a"], ordered=True)
    frame["sample"] = [2, 1, 1, 0, 0]
    pairwise = axis + "p"
    getattr(a, pairwise)["graph"] = csr_matrix(matrix)
    path = tmp_path / "sorted.zarr"
    Plan(
        {"cells": a},
        [PlanStep("annchain:sort", inputs={"adata": "cells"}, axis=axis, by=["split", "sample"])],
        write={"sorted": path},
    ).run()
    actual = ad.read_zarr(path)
    order = [4, 0, 3, 1, 2]
    assert list(getattr(actual, axis).index) == list(frame.index[order])
    np.testing.assert_array_equal(getattr(actual, pairwise)["graph"].toarray(), matrix[order][:, order])
    np.testing.assert_array_equal(actual.X.toarray(), matrix[order] if axis == "obs" else matrix[:, order])
    assert zarr.open_group(path, mode="r")["X/data"].shards is not None


def test_empty_write_target_list_fails_preflight(adata):
    with pytest.raises(PlanError, match="has no targets"):
        Plan({"cells": adata}, [], write={"cells": []}).check()


def test_same_as_uses_fields_before_the_step_writes(adata):
    from annchain import ALL, same_as

    @step(
        "tests:snapshot_before_write",
        inputs={"adata": AnnDataPort(reads=ALL)},
        outputs={
            "adata": AnnDataPort(writes=[["obs", "new"]]),
            "snapshot": AnnDataPort(fields=same_as("adata")),
        },
        impl="test",
    )
    def snapshot(adata):
        before = adata.copy()
        adata.obs["new"] = 1
        return before

    @step("tests:read_snapshot_new", inputs={"adata": AnnDataPort(reads=[["obs", "new"]])}, impl="test")
    def read_new(adata):
        assert "new" in adata.obs

    first = PlanStep(snapshot, inputs={"adata": "cells"})
    second = PlanStep(read_new, inputs={"adata": "snapshot"})
    with pytest.raises(PlanError, match="reads.*new"):
        Plan({"cells": adata}, [first, second]).check()
    assert "new" not in Plan({"cells": adata}, [first]).run()["snapshot"].obs


def test_projected_dataframe_preserves_index_name(tmp_path):
    from annchain._io import read_dataframe

    path = tmp_path / "frame.zarr"
    frame = pd.DataFrame({"value": [1], "unused": [2]}, index=pd.Index(["r0"], name="cell"))
    write_dataframe(path, frame)
    pd.testing.assert_frame_equal(read_dataframe(path, ["value"]), frame[["value"]])


def test_concurrent_writers_do_not_share_staging(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    from annchain._io import _atomic

    output = tmp_path / "out.zarr"
    first_staged, second_staged, first_published = Event(), Event(), Event()

    def first():
        try:
            with _atomic(output) as stage:
                stage.mkdir()
                (stage / "first").write_text("complete")
                first_staged.set()
                assert second_staged.wait(10)
        finally:
            first_published.set()

    def second():
        assert first_staged.wait(10)
        with _atomic(output) as stage:
            stage.mkdir()
            (stage / "second").write_text("partial")
            second_staged.set()
            assert first_published.wait(10)
            assert (stage / "second").exists()

    with ThreadPoolExecutor(max_workers=2) as pool:
        a, b = pool.submit(first), pool.submit(second)
        a.result()
        with pytest.raises(FileExistsError, match="out.zarr"):
            b.result()
    assert [path.name for path in output.iterdir()] == ["first"]
    assert not list(tmp_path.glob(".*partial*"))
