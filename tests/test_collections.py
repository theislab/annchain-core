import json

import numpy as np
import pytest
from toy import Bag, double

from annchain_core import Plan, PlanError, step
from annchain_core.fields import SameFieldsAs


@step("tests:total_each", reads={"bags": [["a"]]}, writes={"bags": [["total"]]})
def total_each(bags: dict[str, Bag]):
    """The total of ``a`` into ``total``, for every member."""
    return {k: {("total",): np.asarray([b["a",].sum()])} for k, b in bags.items()}


@step("tests:stack", reads={"bags": [["a"]]}, outputs={"stacked": (Bag, [["a"]])})
def stack(bags: dict[str, Bag]):
    """``a`` of every member, stacked in member order."""
    assert all(set(b) == {("a",)} for b in bags.values())  # each member holds only what is read
    return Bag({("a",): np.concatenate([b["a",] for b in bags.values()])})


@step("tests:total_first", reads={"bags": [["a"]]}, writes={"bags": [["total"]]})
def total_first(bags: dict[str, Bag]):
    """Declares ``total`` of every member, writes only the first."""
    first = next(iter(bags))
    return {k: {("total",): np.ones(1)} if k == first else {} for k in bags}


def _takes_bags(bags: dict[str, Bag]): ...


def one(a=1.0, field="a"):
    return Bag({(field,): np.full(2, a)})


def members(s, bags):
    inputs = {"bags": {name: name for name in bags}}
    return Plan(bags, [{"step": s, "inputs": inputs}], returns=dict.fromkeys([*bags, *s.outputs])).run()


def test_a_plan_binds_each_member():
    bags = {"y": one(1.0), "x": Bag({("a",): np.zeros(1), ("z",): np.ones(1)})}
    result = members(total_each, bags)
    assert [b["total",][0] for b in result.values()] == [2.0, 0.0]
    assert all(("total",) not in b for b in bags.values())
    assert members(stack, bags)["stacked"]["a",].tolist() == [1, 1, 0]


def test_writes_to_an_input_and_a_collection():
    returned = {"single": {"out": np.ones(1)}, "parts": {"a": {}, "b": {}}}

    @step("tests:write_both", writes={"single": ["out"], "parts": ["other"]})
    def both(single: Bag, parts: dict[str, Bag], *, out: tuple, other: tuple | None = None):
        return returned

    spec = {"step": both, "inputs": {"single": "x", "parts": {"a": "y", "b": "z"}}, "out": ["b"]}
    plan = Plan({"x": one(), "y": one(), "z": one()}, [spec], returns={"x": None, "y": None})
    got = plan.run()
    assert ("b",) in got["x"] and set(got["y"]) == {("a",)}

    del returned["parts"]
    with pytest.raises(ValueError, match="writes to"):
        plan.run()
    returned["parts"] = {"a": {}}
    with pytest.raises(ValueError, match="every member"):
        plan.run()
    returned["parts"]["b"] = 1
    with pytest.raises(TypeError, match=r"parts\[b\].*as a dict"):
        plan.run()


def test_a_plan_file_names_each_member(tmp_path):
    for name, a in (("one", [1, 2]), ("two", [3])):
        (tmp_path / f"{name}.json").write_text(json.dumps({"a": a}))
    plan = tmp_path / "plan.yml"
    plan.write_text(
        """inputs: {f1: one.json, f2: two.json}
steps:
  - {step: "tests:load", inputs: {source: f1}, outputs: {bag: b1}}
  - {step: "tests:load", inputs: {source: f2}, outputs: {bag: b2}}
  - {step: "tests:total_each", inputs: {bags: {first: b1, second: b2}}}
  - {step: "tests:stack", inputs: {bags: {first: b1, second: b2}}}
returns: {stacked: null}
"""
    )
    assert Plan.load(plan).run()["stacked"]["a",].tolist() == [1, 2, 3]
    Plan.load(plan).to_yaml(again := tmp_path / "again.yml")
    assert Plan.load(again).steps[3].inputs == {"bags": {"first": "b1", "second": "b2"}}


def test_what_is_written_to_each_member_is_known_to_later_steps():
    x, y = one(), one(2.0)
    plan = Plan(
        {"x": x, "y": y},
        [
            {"step": total_each, "inputs": {"bags": {"x": "x", "y": "y"}}},
            {"step": double, "inputs": {"bag": "y"}, "src": ["total"], "out": ["t"]},
        ],
        returns={"x": [["total"]], "y": None},
    )
    result = plan.run()
    assert ("total",) in result["x"]  # written as a member
    assert result["y"]["t",].tolist() == [8.0]


@pytest.mark.parametrize(
    ("do", "error", "message"),
    [
        (
            lambda: members(total_each, {"x": one(), "y": one(field="z")}),
            PlanError,
            r"reads \['\[a\]'\] of 'y', which no input",
        ),
        (
            lambda: members(total_each, {}),
            PlanError,
            r"input 'bags' takes several objects: bind it to \{member: object, \.\.\.\}",
        ),
        (
            lambda: Plan({"bags": {"x": one()}}, [{"step": total_each, "inputs": {"bags": "bags"}}]).check(),
            PlanError,
            r"input 'bags' takes several objects: bind it to \{member: object, \.\.\.\}, not 'bags'",
        ),
        (
            lambda: Plan(
                {"bag": {"x": one()}}, [{"step": double, "inputs": {"bag": "bag"}, "src": ["a"], "out": ["b"]}]
            ).check(),
            PlanError,
            "'bag' is of type dict; the step takes tests:bag",
        ),
        (
            lambda: Plan({"x": one()}, [{"step": total_each, "inputs": {"bags": {"a": "x", "b": "x"}}}]).check(),
            PlanError,
            "binds one object to two of its inputs or members",
        ),
        (
            lambda: Plan(
                {"x": one(), "y": one()}, [{"step": total_each, "inputs": {"bags": {"a": "x", "b": "y"}}}] * 2
            ).check(),
            PlanError,
            r"would overwrite \['\[total\]'\] of 'x'",
        ),
        (
            lambda: members(total_first, {"x": one(), "y": one()}),
            ValueError,
            r"did not return \['\[total\]'\] of 'bags\[y\]'",
        ),
        (
            lambda: step("tests:copy_all", outputs={"o": SameFieldsAs("bags")})(_takes_bags).inputs,
            TypeError,
            r"new output 'o' is SameFieldsAs\('bags'\), of several objects",
        ),
    ],
    ids=[
        "a field missing on one member",
        "no members",
        "a dict as one object",
        "several objects for one input",
        "one object as two members",
        "a field written twice",
        "a field written on one member",
        "a copy of several objects",
    ],
)
def test_a_collection_mistake_is_refused(do, error, message):
    with pytest.raises(error, match=message):
        do()


def test_members_keep_distinct_fields_for_later_reads_and_returns():
    steps = [
        {"step": total_each, "inputs": {"bags": {"first": "x", "second": "y"}}},
        {"step": double, "inputs": {"bag": "y"}, "src": ["total"], "out": ["twice"]},
    ]
    result = Plan({"x": one(), "y": one(2)}, steps, returns={"x": [["a"]], "y": [["twice"]]}).run()
    assert set(result["x"]) == {("a",)}
    assert set(result["y"]) == {("twice",)}
    assert result["y"]["twice",].tolist() == [8]
