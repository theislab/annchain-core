import json

import numpy as np
import pytest
from toy import Bag, double

from annchain import Plan, PlanError, step
from annchain.fields import SameFieldsAs


@step("tests:total_each", reads={"bags": [["a"]]}, writes={"bags": [["total"]]})
def total_each(bags: dict[str, Bag]):
    """The total of ``a`` into ``total``, for every member."""
    for b in bags.values():
        b["total",] = np.asarray([b["a",].sum()])


@step("tests:stack", reads={"bags": [["a"]]}, outputs={"stacked": (Bag, [["a"]])})
def stack(bags: dict[str, Bag]):
    """``a`` of every member, stacked in member order."""
    assert all(set(b) == {("a",)} for b in bags.values())  # each member holds only what is read
    return Bag({("a",): np.concatenate([b["a",] for b in bags.values()])})


@step("tests:total_first", reads={"bags": [["a"]]}, writes={"bags": [["total"]]})
def total_first(bags: dict[str, Bag]):
    """Declares ``total`` of every member, writes only the first."""
    next(iter(bags.values()))["total",] = np.ones(1)


def _takes_bags(bags: dict[str, Bag]): ...


def one(a=1.0, field="a"):
    return Bag({(field,): np.full(2, a)})


def test_a_direct_call_takes_a_dict_and_binds_each_member():
    bags = {"y": one(1.0), "x": Bag({("a",): np.zeros(1), ("z",): np.ones(1)})}
    total_each(bags)
    assert [b["total",][0] for b in bags.values()] == [2.0, 0.0]
    assert stack(bags)["a",].tolist() == [1, 1, 0]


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
    )
    plan.run()
    assert y["t",].tolist() == [8.0] and ("total",) in x


@pytest.mark.parametrize(
    ("do", "error", "message"),
    [
        (
            lambda: total_each({"x": one(), "y": one(field="z")}),
            PlanError,
            r"reads \['\[a\]'\] of 'bags\[y\]', which no input",
        ),
        (
            lambda: total_each({}),
            PlanError,
            r"input 'bags' takes several objects: bind it to \{member: object, \.\.\.\}",
        ),
        (
            lambda: Plan({"bags": {"x": one()}}, [{"step": total_each, "inputs": {"bags": "bags"}}]).check(),
            PlanError,
            r"input 'bags' takes several objects: bind it to \{member: object, \.\.\.\}, or to an output of several, "
            r"not 'bags'",
        ),
        (
            lambda: double({"x": one()}, src=["a"], out=["b"]),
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
        (lambda: total_first({"x": one(), "y": one()}), ValueError, r"did not write \['\[total\]'\] of 'bags\[y\]'"),
        (
            lambda: step("tests:several_with_fields", outputs={"o": (dict[str, Bag], [["a"]])})(_takes_bags).inputs,
            TypeError,
            r"new output 'o' of several objects is SameFieldsAs a collection input, or dict\[str, T\] alone",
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
        "several objects with declared fields",
    ],
)
def test_a_collection_mistake_is_refused(do, error, message):
    with pytest.raises(error, match=message):
        do()


@step("tests:pick", reads={"bags": [["a"]]}, outputs={"picked": SameFieldsAs("bags")})
def pick(bags: dict[str, Bag]):
    """Every member, holding only ``a``: several objects."""
    return dict(bags)


@step("tests:pick_unknown", outputs={"picked": dict[str, Bag]})
def pick_unknown(bags: dict[str, Bag]):
    """Every member as it is, its fields known once the step runs."""
    return dict(bags)


@step("tests:pick_whole", outputs={"picked": SameFieldsAs("bags")})
def pick_whole(bags: dict[str, Bag]):
    """Every member whole."""
    return dict(bags)


def test_each_member_keeps_its_own_fields():
    picked = pick_whole({"x": one(), "y": Bag({("a",): np.zeros(1), ("z",): np.ones(1)})})
    assert (set(picked["x"]), set(picked["y"])) == ({("a",)}, {("a",), ("z",)})


def test_an_output_of_several_objects_is_a_dict_of_the_members():
    x, y = one(), Bag({("a",): np.zeros(1), ("z",): np.ones(1)})
    picked = pick({"x": x, "y": y})
    assert set(picked) == {"x", "y"}
    assert set(picked["y"]) == {("a",)}  # only what it reads


def test_a_plan_returns_several_objects_and_later_steps_take_them_by_name(tmp_path):
    for name, a in (("one", [1, 2]), ("two", [3])):
        (tmp_path / f"{name}.json").write_text(json.dumps({"a": a}))
    plan = tmp_path / "plan.yml"
    plan.write_text(
        """inputs: {f1: one.json, f2: two.json}
steps:
  - {step: "tests:load", inputs: {source: f1}, outputs: {bag: b1}}
  - {step: "tests:load", inputs: {source: f2}, outputs: {bag: b2}}
  - {step: "tests:pick", inputs: {bags: {first: b1, second: b2}}, outputs: {picked: both}}
  - {step: "tests:total_each", inputs: {bags: both}}
  - {step: "tests:pick", inputs: {bags: both}, outputs: {picked: out}}
"""
    )
    got = Plan.load(plan).run()["out"]
    assert {k: v["a",].tolist() for k, v in got.items()} == {"first": [1, 2], "second": [3]}
    Plan.load(plan).to_yaml(again := tmp_path / "again.yml")
    assert Plan.load(again).steps[3].inputs == {"bags": "both"}


def test_the_planner_knows_each_members_fields():
    plan = Plan(
        {"x": one(), "y": one()},
        [
            {"step": pick, "inputs": {"bags": {"x": "x", "y": "y"}}, "outputs": {"picked": "both"}},
            {"step": total_each, "inputs": {"bags": "both"}},
            {"step": total_each, "inputs": {"bags": "both"}},
        ],
    )
    with pytest.raises(PlanError, match=r"step 3 .* would overwrite \['\[total\]'\] of 'both\[x\]'"):
        plan.check()
    assert pick.bind()["outputs"]["picked"]["type"] == "dict[str, tests:bag]"


def test_members_known_once_the_step_runs_are_checked_then():
    x, y = one(), one(field="z")
    plan = Plan(
        {"x": x, "y": y},
        [
            {"step": pick_unknown, "inputs": {"bags": {"x": "x", "y": "y"}}, "outputs": {"picked": "both"}},
            {"step": total_each, "inputs": {"bags": "both"}},
        ],
    )
    plan.check()  # nothing known of the members yet
    with pytest.raises(ValueError, match=r"reads \['\[a\]'\] of 'bags\[y\]'"):
        plan.run()


@step("tests:pick_one", reads={"bags": [["a"]]}, outputs={"picked": SameFieldsAs("bags")})
def pick_one(bags: dict[str, Bag]):
    """Declares every member, returns the first."""
    k = next(iter(bags))
    return {k: bags[k]}


@step("tests:pick_as_one", outputs={"picked": dict[str, Bag]})
def pick_as_one(bags: dict[str, Bag]):
    """Declares several objects, returns one."""
    return next(iter(bags.values()))


@pytest.mark.parametrize(
    ("do", "error", "message"),
    [
        (
            lambda: pick_one({"x": one(), "y": one()}),
            ValueError,
            r"output 'picked' has the members \['x'\]; 'bags' has",
        ),
        (lambda: pick_as_one({"x": one()}), TypeError, "output 'picked' is several objects, a dict by name"),
        (
            lambda: Plan(
                {"x": one()},
                [
                    {"step": pick, "inputs": {"bags": {"x": "x"}}, "outputs": {"picked": "both"}},
                    {"step": double, "inputs": {"bag": "both"}, "src": ["a"], "out": ["b"]},
                ],
            ).check(),
            PlanError,
            "input 'bag' takes one object; 'both' is several",
        ),
    ],
    ids=["other members", "one object for several", "several objects for one input"],
)
def test_an_output_of_several_mistake_is_refused(do, error, message):
    with pytest.raises(error, match=message):
        do()
