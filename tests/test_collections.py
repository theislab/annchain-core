import numpy as np
import pytest
from toy import Bag, double

from annchain import Plan, PlanError, implementation, step
from annchain._fieldpaths import EVERY_MEMBER, within


@step("tests:total_each", reads={"bags": [["a"]]}, writes={"bags": [["total"]]})
def total_each(bags: list[Bag]):
    """The total of ``a`` into ``total``, for every member."""


@implementation(total_each, name="numpy", accepts={"bags": {("a",): "annchain:numpy"}}, produces={})
def _total_each(bags):
    for b in bags:
        b["total",] = np.asarray([b["a",].sum()])


@step("tests:stack", reads={"bags": [["a"]]}, outputs={"stacked": (Bag, [["a"]])})
def stack(bags: dict[str, Bag]):
    """``a`` of every member, stacked in key order."""


@implementation(stack, name="numpy", accepts={}, produces={})
def _stack(bags):
    assert all(set(b) == {("a",)} for b in bags.values())
    return Bag({("a",): np.concatenate([bags[k]["a",] for k in sorted(bags)])})


def test_a_field_declared_on_a_collection_is_that_field_of_every_member():
    bags = [Bag({("a",): np.ones(2)}), Bag({("a",): np.arange(3.0), ("z",): np.zeros(1)})]
    total_each(bags)
    assert [b["total",][0] for b in bags] == [2.0, 3.0]
    assert stack({"y": Bag({("a",): np.ones(1)}), "x": Bag({("a",): np.zeros(1), ("z",): np.ones(1)})})[
        "a",
    ].tolist() == [0, 1]


def test_an_error_names_the_member():
    with pytest.raises(KeyError, match=r"\[1\] has no \['\[a\]'\]"):
        total_each([Bag({("a",): np.ones(2)}), Bag({("z",): np.ones(2)})])


def test_a_step_on_one_value_does_not_take_a_collection():
    with pytest.raises(PlanError, match="'bag' is of type list; the step takes tests:bag"):
        double([Bag({("a",): np.ones(2)})], src=["a"], out=["b"])


def test_the_planner_follows_member_fields():
    plan = Plan(
        {"bags": [Bag({("a",): np.ones(2)})]},
        [{"step": total_each, "inputs": {"bags": "bags"}}, {"step": total_each, "inputs": {"bags": "bags"}}],
    )
    with pytest.raises(PlanError, match=r"would overwrite \['\[\*, total\]'\]"):
        plan.check()


def test_a_member_named_star_is_one_member():
    assert within((0, "a"), (EVERY_MEMBER, "a"))
    assert not within((0, "a"), ("*", "a"))
