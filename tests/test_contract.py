"""The step contract and the write path, as docs/spec.md states them: what a step is given, what it may do with it,
and that a target path holds either nothing or a complete store."""

import anndata as ad
import dask.array as da
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
import zarr

import annchain._plan as plan_module
from annchain import AnnDataPort, DataFramePort, Plan, PlanError, PlanStep, X, register_implementation, run_step, step
from annchain._io import write_dataframe
from annchain.types import CPU_ARRAYS, DASK_FORMS

given: dict = {}


@step(
    "tests:keep_what_it_gets",
    inputs={"adata": AnnDataPort(reads=[["layers", None], ["uns", "lst"], ["obsm", "df"]])},
    outputs={"adata": AnnDataPort(writes=["out"])},
    impl="test",
)
def keep_what_it_gets(adata, *, out):
    given.update(x=adata.X, lst=adata.uns["lst"], df=adata.obsm["df"])
    adata.uns["lst"].append(99)  # copies: lost, not refused
    adata.obsm["df"].iloc[0, 0] = 99.0
    adata.obs[out[1]] = 1


def test_a_step_gets_arrays_shared_read_only_and_everything_else_as_a_copy(adata):
    x = sp.csr_matrix(adata.X)
    x.indices, x.indptr = x.indices.astype(np.int64), x.indptr.astype(np.int64)
    adata.X, adata.uns["lst"] = x, [1, 2]
    adata.obsm["df"] = pd.DataFrame({"a": np.zeros(adata.n_obs)}, index=adata.obs_names)
    keep_what_it_gets(adata, out=["obs", "k"])
    assert given["x"].indices.dtype == np.int64 and not given["x"].indices.flags.writeable  # dtype kept, read-only
    assert np.shares_memory(given["x"].data, x.data)  # shared, not copied
    assert adata.uns["lst"] == [1, 2] and adata.obsm["df"].iloc[0, 0] == 0.0


@step(
    "tests:replace_x",
    inputs={"adata": AnnDataPort(reads=[["layers", None]])},
    outputs={"adata": AnnDataPort(writes=["out"])},
    impl="test",
)
def replace_x(adata, *, out):
    adata.X = adata.X.copy()
    adata.obs[out[1]] = 1


@step(
    "tests:touch_other",
    inputs={"a": AnnDataPort(reads=[]), "b": AnnDataPort(reads=[])},
    outputs={"a": AnnDataPort(writes=["out"])},
    impl="test",
)
def touch_other(a, b, *, out):
    a.obs[out[1]] = 1
    b.obs["sneaky"] = 1  # b is not written to


@step(
    "tests:two_frames",
    inputs={"adata": AnnDataPort(reads=[])},
    outputs={"d": DataFramePort(columns=[["v"]]), "e": DataFramePort(columns=[["v"]])},
    impl="test",
)
def two_frames(adata):
    frame = pd.DataFrame({"v": [1]})
    return {"d": frame, "e": frame, "extra": frame}


@step(
    "tests:lazy_out",
    inputs={"adata": AnnDataPort(reads=[["layers", None]])},
    outputs={"adata": AnnDataPort(writes=["out"])},
    impl="test",
)
def lazy_out(adata, *, out):
    adata.layers[out[1]] = adata.X  # lazy from disk; anndata computes it when writing


register_implementation(lazy_out, accepts={"adata": {("layers", None): CPU_ARRAYS + DASK_FORMS}})


def test_the_engine_refuses_what_breaks_the_contract(adata, base, tmp_path):
    with pytest.raises(ValueError, match="replaced"):
        replace_x(adata, out=["obs", "r"])
    with pytest.raises(ValueError, match=r"undeclared \[.\[\"obs\", \"sneaky\"\]"):
        touch_other(adata.copy(), adata.copy(), out=["obs", "t"])
    with pytest.raises(ValueError, match=r"undeclared outputs \['extra'\]"):
        two_frames(adata)
    run_step("tests:lazy_out", {"adata": base}, {"adata": tmp_path / "o.zarr"}, {"out": ["layers", "copy"]})
    np.testing.assert_array_equal(ad.read_zarr(tmp_path / "o.zarr").layers["copy"].toarray(), adata.X.toarray())


@step(
    "tests:needs_memory",
    inputs={"adata": AnnDataPort(reads=[["layers", None]])},
    outputs={"adata": AnnDataPort(writes=["out"])},
    impl="test",
)
def needs_memory(adata, *, out):
    given["x"] = adata.X
    adata.obs[out[1]] = 1


def test_a_step_without_accepted_forms_gets_the_existing_value(adata):
    adata.X = da.from_array(adata.X.toarray(), chunks=(50, -1))
    needs_memory(adata, out=["obs", "m"])
    assert given["x"] is adata.X


def test_one_object_bound_to_two_inputs_is_refused(base):
    plan = Plan({"a": str(base)}, [PlanStep("tests:touch_other", inputs={"a": "a", "b": "a"}, out=["obs", "t"])])
    with pytest.raises(PlanError, match="binds one object to two of its inputs"):
        plan.check()


def test_a_target_path_holds_nothing_or_a_complete_store(base, tmp_path):
    a, b = tmp_path / "t.zarr", tmp_path / "." / "t.zarr"  # the same path, written differently
    norm = [PlanStep("scanpy:add_normalized", inputs={"adata": "a"}, use=X, out=["layers", "n"])]
    with pytest.raises(PlanError, match="targets more than once"):
        Plan({"a": str(base)}, norm, {"a": [{"path": str(a), "fields": []}, str(b)]}).check()
    steps = [
        *norm,
        PlanStep("annchain:add_mask", inputs={"adata": "a"}, use=["obs", "drug"], values=["d1"], out=["obs", "m"]),
    ]
    plan = Plan({"a": str(base)}, steps, {"a": str(tmp_path / "ok.zarr")})
    plan.run()
    assert zarr.open_group(tmp_path / "ok.zarr").attrs["annchain"]["fields"]  # complete, attrs included
    assert not list(tmp_path.glob(".*partial*"))  # no temporary store left
    run_step(
        "annchain:select", {"adata": base}, {"selected": tmp_path / "sel.zarr"}, {"axis": "var", "names": ["m0", "m1"]}
    )
    assert (
        zarr.open_group(tmp_path / "sel.zarr").attrs["annchain"]["step"]["step"] == "annchain:select"
    )  # what wrote it


def test_standalone_takes_stores_not_objects(tmp_path):
    params = {"use": X, "out": ["layers", "lognorm"]}
    target, adata = tmp_path / "o.zarr", ad.AnnData(np.ones((2, 2)))
    for src in (adata, {"base": "x.zarr"}):
        with pytest.raises(TypeError, match="needs a store path"):
            run_step("scanpy:add_normalized", {"adata": src}, {"adata": target}, params)
    assert not target.exists() and "lognorm" not in adata.layers  # nothing written, the object untouched


def test_standalone_rejects_duplicate_targets_before_calling_the_step(tmp_path):
    output = AnnDataPort(fields=[["uns", "v"]])

    @step("tests:standalone_duplicate_targets", inputs={}, outputs={"left": output, "right": output}, impl="test")
    def produce():
        raise AssertionError("an invalid target layout must not run the implementation")

    target = tmp_path / "same.zarr"
    with pytest.raises(PlanError, match="targets more than once"):
        run_step(produce, {}, {"left": target, "right": target}, {})
    assert not target.exists()


def test_standalone_binds_once_and_preserves_dataframe_projection(tmp_path, monkeypatch):
    frame = pd.DataFrame({"needed": [1], "unused": [2]})
    write_dataframe(path := tmp_path / "input.zarr", frame)
    calls = []
    original = plan_module.read_dataframe

    def read(path, columns=None):
        calls.append(columns)
        return original(path, columns)

    monkeypatch.setattr(plan_module, "read_dataframe", read)
    checked = []

    @step(
        "tests:standalone_dataframe_projection",
        inputs={"frame": DataFramePort(reads=[["needed"]])},
        check=checked.append,
        impl="test",
    )
    def consume(frame):
        assert list(frame.columns) == ["needed"]

    run_step(consume, {"frame": path}, {}, {})
    assert checked == [{}]
    assert calls == [["needed"]]
    assert Plan({"frame": path}, [{"step": consume, "inputs": {"frame": "frame"}}]).run()["frame"].equals(frame)


def test_a_failed_write_leaves_no_targets(base, tmp_path, monkeypatch):
    writes = []
    original = plan_module.write_store

    def failing(path, *a, **k):
        writes.append(path)
        if len(writes) == 2:
            raise OSError("disk full")
        return original(path, *a, **k)

    monkeypatch.setattr(plan_module, "write_store", failing)
    steps = [
        PlanStep("scanpy:add_normalized", inputs={"adata": "a"}, use=X, out=["layers", "n"]),
        PlanStep("annchain:add_mask", inputs={"adata": "a"}, use=["obs", "drug"], values=["d1"], out=["obs", "m"]),
    ]
    targets = [{"path": str(tmp_path / "n.zarr"), "fields": [["layers", "n"]]}, str(tmp_path / "m.zarr")]
    with pytest.raises(OSError, match="disk full"):
        Plan({"a": str(base)}, steps, {"a": targets}).run()
    assert not (tmp_path / "n.zarr").exists() and not (tmp_path / "m.zarr").exists()


@step(
    "tests:lazy_new",
    inputs={"adata": AnnDataPort(reads=[["layers", None]])},
    outputs={"made": AnnDataPort(fields=[["layers", None]])},
    impl="test",
)
def lazy_new(adata):
    return ad.AnnData(adata.X)  # lazy from disk; anndata computes it when writing


register_implementation(lazy_new, accepts={"adata": {("layers", None): CPU_ARRAYS + DASK_FORMS}})


@step(
    "tests:drop_read",
    inputs={"adata": AnnDataPort(reads=[["obs", "drug"]])},
    outputs={"adata": AnnDataPort(writes=["out"])},
    impl="test",
)
def drop_read(adata, *, out):
    del adata.obs["drug"]
    adata.obs[out[1]] = 1


@step(
    "tests:stray_return",
    inputs={"adata": AnnDataPort(reads=[])},
    outputs={"adata": AnnDataPort(writes=["out"])},
    impl="test",
)
def stray_return(adata, *, out):
    adata.obs[out[1]] = 1
    return adata


@step(
    "tests:store_then_bad_frame",
    inputs={"adata": AnnDataPort(reads=[])},
    outputs={"adata": AnnDataPort(writes=["out"]), "table": DataFramePort(columns=[["v"]])},
    impl="test",
)
def store_then_bad_frame(adata, *, out):
    adata.obs[out[1]] = 1
    return pd.DataFrame({"v": [1]}, index=pd.Index(["v"], name="v"))  # an index named like a column: unwritable


def test_outputs_and_failures_of_a_single_step(adata, base, tmp_path):
    run_step("tests:lazy_new", {"adata": base}, {"made": tmp_path / "m.zarr"}, {})
    np.testing.assert_array_equal(ad.read_zarr(tmp_path / "m.zarr").X.toarray(), adata.X.toarray())
    with pytest.raises(ValueError, match="removed"):
        drop_read(adata, out=["obs", "d"])
    with pytest.raises(ValueError, match="declares no new outputs"):
        stray_return(adata, out=["obs", "s"])
    outputs = {"adata": tmp_path / "s.zarr", "table": tmp_path / "t.zarr"}
    with pytest.raises(ValueError):
        run_step("tests:store_then_bad_frame", {"adata": base}, outputs, {"out": ["obs", "o"]})
    assert not any(p.exists() for p in outputs.values())  # the store written first was removed
