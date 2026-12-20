import anndata as ad
import frames  # noqa: F401
import pandas as pd
import pytest
import zarr

from annchain_core import Chain, InputPaths, Plan, PlanError, step


def write(frame, path):
    ad.io.write_elem(zarr.open_group(path, mode="w"), "/", frame)
    return path


def read(path):
    return ad.io.read_elem(zarr.open_group(path, mode="r")).to_dict("list")


@pytest.fixture
def counts(tmp_path):
    return write(pd.DataFrame({"sample": ["s0", "s1"], "hits": [3, 8], "total": [6, 10]}), tmp_path / "counts.zarr")


def read_step(source="counts", fields=(("hits",), ("total",))):
    return {"step": "example:read_frame", "inputs": {"source": source}, "fields": [list(f) for f in fields]}


def ratio(out="ratio"):
    return {"step": "example:ratio", "inputs": {"frame": "frame"}, "num": ["hits"], "den": ["total"], "out": [out]}


def write_step(target, fields):
    return {"step": "example:write_frame", "inputs": {"frame": "frame"}, "target": str(target), "fields": fields}


def test_a_column_name_must_identify_one_field():
    frame = pd.DataFrame([[3, 5, 6]], columns=["hits", "hits", "total"])
    with pytest.raises(ValueError, match="column names must be unique"):
        Plan({"frame": frame}, [ratio()]).check()


def test_local_column_edits_do_not_reach_the_next_step_or_caller():
    @step("tests:edit_frame", reads={"frame": [["hits"], ["total"]]})
    def edit(frame: pd.DataFrame):
        frame["hits"] = 0
        del frame["total"]
        frame["scratch"] = 1

    frame = pd.DataFrame({"hits": [3, 8], "total": [6, 10]})
    steps = [{"step": edit, "inputs": {"frame": "frame"}}, ratio()]
    result = Plan({"frame": frame}, steps, returns={"frame": None}).run()["frame"]
    assert result.to_dict("list") == {"hits": [3, 8], "total": [6, 10], "ratio": [0.5, 0.8]}
    assert frame.to_dict("list") == {"hits": [3, 8], "total": [6, 10]}


def test_a_step_adds_only_its_column_in_python():
    frame = pd.DataFrame({"hits": [3, 8], "total": [6, 10], "other": [0, 0]})
    result = Plan({"frame": frame}, [ratio()], returns={"frame": None}).run()
    assert "ratio" not in frame
    frame = result["frame"]
    assert frame["ratio"].tolist() == [0.5, 0.8]
    assert list(frame.columns) == ["hits", "total", "other", "ratio"]


def test_a_plan_reads_adds_and_writes(counts, tmp_path):
    steps = [read_step(), ratio(), write_step(out := tmp_path / "ratio.zarr", [["ratio"]])]
    Plan({"counts": InputPaths(counts)}, steps).run()
    assert read(out) == {"ratio": [0.5, 0.8]}


def test_a_missing_column_is_refused_before_anything_runs(counts):
    with pytest.raises(PlanError, match=r"reads \['\[hit\]'\] of 'counts'"):
        Plan({"counts": InputPaths(counts)}, [read_step(fields=[("hit",), ("total",)])]).check()
    with pytest.raises(PlanError, match=r"reads \['\[total\]'\] of 'frame'"):  # this load leaves total out
        Plan({"counts": InputPaths(counts)}, [read_step(fields=[("hits",)]), ratio()]).check()


def test_a_later_plan_reads_what_an_earlier_one_writes(counts, tmp_path):
    out = tmp_path / "ratio.zarr"
    chain = Chain(
        {
            "ratio": {"inputs": {"counts": str(counts)}, "steps": [read_step(), ratio(), write_step(out, [["ratio"]])]},
            "again": {
                "inputs": {"ratios": str(out)},
                "steps": [read_step("ratios", [("ratio",)]), write_step(tmp_path / "again.zarr", [["ratio"]])],
            },
        }
    )
    chain.check()  # ratio.zarr does not exist yet: its columns come from the first plan
    chain.run()
    assert read(tmp_path / "again.zarr") == {"ratio": [0.5, 0.8]}
