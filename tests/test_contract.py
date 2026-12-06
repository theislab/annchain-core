"""The step contract and the write path, as docs/spec.md states them: what a step is given, what it may do with it,
and that a target path holds either nothing or a complete store."""

import shutil

import anndata as ad
import dask.array as da
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
import zarr

import annchain._plan as plan_module
from annchain import Plan, PlanError, PlanStep, X, anndata, dataframe, register_implementation, run_step, step
from annchain._io import write_dataframe
from annchain._plan import _fingerprint
from annchain.types import CPU_ARRAYS, DASK_FORMS

given: dict = {}


@step(
    "keep_what_it_gets",
    inputs={"adata": anndata(reads=[["layers", None], ["uns", "lst"], ["obsm", "df"]])},
    outputs={"adata": anndata(writes=["out"])},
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


@step("replace_x", inputs={"adata": anndata(reads=[["layers", None]])}, outputs={"adata": anndata(writes=["out"])})
def replace_x(adata, *, out):
    adata.X = adata.X.copy()
    adata.obs[out[1]] = 1


@step("touch_other", inputs={"a": anndata(reads=[]), "b": anndata(reads=[])}, outputs={"a": anndata(writes=["out"])})
def touch_other(a, b, *, out):
    a.obs[out[1]] = 1
    b.obs["sneaky"] = 1  # b is not written to


@step(
    "two_frames",
    inputs={"adata": anndata(reads=[])},
    outputs={"d": dataframe(columns=[["v"]]), "e": dataframe(columns=[["v"]])},
)
def two_frames(adata):
    frame = pd.DataFrame({"v": [1]})
    return {"d": frame, "e": frame, "extra": frame}


@step(
    "lazy_out",
    inputs={"adata": anndata(reads=[["layers", None]])},
    outputs={"adata": anndata(writes=["out"])},
)
def lazy_out(adata, *, out):
    adata.layers[out[1]] = adata.X  # lazy from disk: must be refused


register_implementation(lazy_out, accepts={"adata": {("layers", None): CPU_ARRAYS + DASK_FORMS}})


def test_the_engine_refuses_what_breaks_the_contract(adata, base, tmp_path):
    with pytest.raises(ValueError, match="replaced"):
        replace_x(adata, out=["obs", "r"])
    with pytest.raises(ValueError, match=r"undeclared \[.\[\"obs\", \"sneaky\"\]"):
        touch_other(adata.copy(), adata.copy(), out=["obs", "t"])
    with pytest.raises(ValueError, match=r"undeclared outputs \['extra'\]"):
        two_frames(adata)
    with pytest.raises(TypeError, match="lazy or on-disk"):
        run_step("lazy_out", {"adata": base}, {"adata": tmp_path / "o.zarr"}, {"out": ["layers", "copy"]})
    assert not (tmp_path / "o.zarr").exists()


@step("needs_memory", inputs={"adata": anndata(reads=[["layers", None]])}, outputs={"adata": anndata(writes=["out"])})
def needs_memory(adata, *, out):
    given["x"] = adata.X
    adata.obs[out[1]] = 1


def test_a_step_without_backed_gets_lazy_elements_loaded(adata):
    adata.X = da.from_array(adata.X.toarray(), chunks=(50, -1))
    needs_memory(adata, out=["obs", "m"])
    assert isinstance(given["x"], np.ndarray)


def test_one_object_bound_to_two_inputs_is_refused(base):
    plan = Plan({"a": str(base)}, [PlanStep("touch_other", inputs={"a": "a", "b": "a"}, out=["obs", "t"])])
    with pytest.raises(PlanError, match="binds one object to two of its inputs"):
        plan.check()


def test_a_target_path_holds_nothing_or_a_complete_store(base, tmp_path):
    a, b = tmp_path / "t.zarr", tmp_path / "." / "t.zarr"  # the same path, written differently
    norm = [PlanStep("add_normalized", inputs={"adata": "a"}, use=X, out=["layers", "n"])]
    with pytest.raises(PlanError, match="targets more than once"):
        Plan({"a": str(base)}, norm, {"a": [{"path": str(a), "fields": []}, str(b)]}).check()
    steps = [*norm, PlanStep("add_mask", inputs={"adata": "a"}, use=["obs", "drug"], values=["d1"], out=["obs", "m"])]
    plan = Plan({"a": str(base)}, steps, {"a": str(tmp_path / "ok.zarr")})
    plan.run()
    assert zarr.open_group(tmp_path / "ok.zarr").attrs["annchain"]["fields"]  # complete, attrs included
    assert not list(tmp_path.glob(".*partial*"))  # no temporary store left
    run_step("select", {"adata": base}, {"selected": tmp_path / "sel.zarr"}, {"axis": "var", "names": ["m0", "m1"]})
    assert zarr.open_group(tmp_path / "sel.zarr").attrs["annchain"]["step"]["step"] == "select"  # what wrote it


def test_standalone_takes_stores_not_objects(tmp_path):
    params = {"use": X, "out": ["layers", "lognorm"]}
    target, adata = tmp_path / "o.zarr", ad.AnnData(np.ones((2, 2)))
    for src in (adata, {"base": "x.zarr"}):
        with pytest.raises(TypeError, match="needs a store path"):
            run_step("add_normalized", {"adata": src}, {"adata": target}, params)
    assert not target.exists() and "lognorm" not in adata.layers  # nothing written, the object untouched


def test_standalone_rejects_duplicate_targets_before_calling_the_step(tmp_path):
    output = anndata(fields=[["uns", "v"]])

    @step("standalone_duplicate_targets", inputs={}, outputs={"left": output, "right": output})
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

    @step("standalone_dataframe_projection", inputs={"frame": dataframe(reads=[["needed"]])}, check=checked.append)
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
        PlanStep("add_normalized", inputs={"adata": "a"}, use=X, out=["layers", "n"]),
        PlanStep("add_mask", inputs={"adata": "a"}, use=["obs", "drug"], values=["d1"], out=["obs", "m"]),
    ]
    targets = [{"path": str(tmp_path / "n.zarr"), "fields": [["layers", "n"]]}, str(tmp_path / "m.zarr")]
    with pytest.raises(OSError, match="disk full"):
        Plan({"a": str(base)}, steps, {"a": targets}).run()
    assert not (tmp_path / "n.zarr").exists() and not (tmp_path / "m.zarr").exists()


def test_resume_notices_a_dataframe_with_other_rows(tmp_path):
    df = tmp_path / "table.zarr"
    write_dataframe(df, pd.DataFrame({"v": [1.0, 2.0]}, index=["a", "b"]))
    before = _fingerprint(str(df))
    shutil.rmtree(df)
    write_dataframe(df, pd.DataFrame({"v": [1.0, 2.0]}, index=["a", "c"]))
    assert _fingerprint(str(df)) != before


@step(
    "lazy_new",
    inputs={"adata": anndata(reads=[["layers", None]])},
    outputs={"made": anndata(fields=[["layers", None]])},
)
def lazy_new(adata):
    return ad.AnnData(adata.X)  # lazy from disk: must be refused


register_implementation(lazy_new, accepts={"adata": {("layers", None): CPU_ARRAYS + DASK_FORMS}})


@step("drop_read", inputs={"adata": anndata(reads=[["obs", "drug"]])}, outputs={"adata": anndata(writes=["out"])})
def drop_read(adata, *, out):
    del adata.obs["drug"]
    adata.obs[out[1]] = 1


@step("stray_return", inputs={"adata": anndata(reads=[])}, outputs={"adata": anndata(writes=["out"])})
def stray_return(adata, *, out):
    adata.obs[out[1]] = 1
    return adata


@step(
    "store_then_bad_frame",
    inputs={"adata": anndata(reads=[])},
    outputs={"adata": anndata(writes=["out"]), "table": dataframe(columns=[["v"]])},
)
def store_then_bad_frame(adata, *, out):
    adata.obs[out[1]] = 1
    return pd.DataFrame({"v": [1]}, index=pd.Index(["v"], name="v"))  # an index named like a column: unwritable


def test_outputs_and_failures_of_a_single_step(adata, base, tmp_path):
    with pytest.raises(TypeError, match="lazy or on-disk"):
        run_step("lazy_new", {"adata": base}, {"made": tmp_path / "m.zarr"}, {})
    with pytest.raises(ValueError, match="removed"):
        drop_read(adata, out=["obs", "d"])
    with pytest.raises(ValueError, match="declares no new outputs"):
        stray_return(adata, out=["obs", "s"])
    outputs = {"adata": tmp_path / "s.zarr", "table": tmp_path / "t.zarr"}
    with pytest.raises(ValueError):
        run_step("store_then_bad_frame", {"adata": base}, outputs, {"out": ["obs", "o"]})
    assert not any(p.exists() for p in outputs.values())  # the store written first was removed


def test_a_dataframe_with_a_numeric_index_has_a_fingerprint(tmp_path):
    write_dataframe(tmp_path / "t.zarr", pd.DataFrame({"v": [1.0, 2.0]}))
    assert _fingerprint(str(tmp_path / "t.zarr"))["index"]


def test_a_single_step_records_what_it_read_so_a_rebuilt_input_reruns_later_plans(make, tmp_path):
    make().write_zarr(a := tmp_path / "a.zarr")
    other = make()
    other.obs_names = [f"x{i}" for i in range(other.n_obs)]  # other cells
    other.write_zarr(b := tmp_path / "b.zarr")
    sel = tmp_path / "sel.zarr"
    names = np.array(["m0", "m1"])  # numpy parameters are recorded as lists
    run_step("select", {"adata": a}, {"selected": sel}, {"axis": "var", "names": names})
    later = Plan({"s": str(sel)}, [PlanStep("add_normalized", inputs={"adata": "s"}, use=X, out=["layers", "n"])])
    later = Plan(later.inputs, later.steps, {"s": str(tmp_path / "out.zarr")})
    later.run()
    shutil.rmtree(sel)
    run_step("select", {"adata": b}, {"selected": sel}, {"axis": "var", "names": names})  # rebuilt from other cells
    with pytest.raises(PlanError, match="changed since"):
        later.run()
