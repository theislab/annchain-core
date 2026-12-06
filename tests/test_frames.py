import pandas as pd
import pytest
from frames import add_ratio

from annchain import Chain, InputPaths, Plan, PlanError


@pytest.fixture
def counts(tmp_path):
    pd.DataFrame({"sample": ["s0", "s1"], "hits": [3, 8], "total": [6, 10]}).to_csv(
        path := tmp_path / "counts.csv", index=False
    )
    return path


def read(source="counts", fields=(("hits",), ("total",))):
    return {"step": "example:read_csv", "inputs": {"source": source}, "fields": [list(f) for f in fields]}


def ratio(out="ratio"):
    return {"step": "example:add_ratio", "inputs": {"frame": "frame"}, "num": ["hits"], "den": ["total"], "out": [out]}


def write(target, fields):
    return {"step": "example:write_csv", "inputs": {"frame": "frame"}, "target": str(target), "fields": fields}


def test_a_step_adds_only_its_column_in_python():
    frame = pd.DataFrame({"hits": [3, 8], "total": [6, 10], "other": [0, 0]})
    add_ratio(frame, num=["hits"], den=["total"], out=["ratio"])
    assert frame["ratio"].tolist() == [0.5, 0.8]
    assert list(frame.columns) == ["hits", "total", "other", "ratio"]


def test_a_plan_reads_adds_and_writes(counts, tmp_path):
    Plan({"counts": InputPaths(counts)}, [read(), ratio(), write(out := tmp_path / "ratio.csv", [["ratio"]])]).run()
    assert pd.read_csv(out).to_dict("list") == {"ratio": [0.5, 0.8]}


def test_a_missing_column_is_refused_before_anything_runs(counts):
    with pytest.raises(PlanError, match=r"\[hit\].*are not stored"):
        Plan({"counts": InputPaths(counts)}, [read(fields=[("hit",), ("total",)])]).check()
    with pytest.raises(PlanError, match=r"reads \['\[total\]'\] of 'frame'"):  # this load leaves total out
        Plan({"counts": InputPaths(counts)}, [read(fields=[("hits",)]), ratio()]).check()


def test_a_later_plan_reads_what_an_earlier_one_writes(counts, tmp_path):
    out = tmp_path / "ratio.csv"
    chain = Chain(
        {
            "ratio": {"inputs": {"counts": str(counts)}, "steps": [read(), ratio(), write(out, [["ratio"]])]},
            "again": {
                "inputs": {"ratios": str(out)},
                "steps": [read("ratios", [("ratio",)]), write(tmp_path / "again.csv", [["ratio"]])],
            },
        }
    )
    chain.check()  # ratio.csv does not exist yet: its columns come from the first plan
    chain.run()
    assert pd.read_csv(tmp_path / "again.csv").to_dict("list") == {"ratio": [0.5, 0.8]}
