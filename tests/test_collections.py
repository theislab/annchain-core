import numpy as np
import pytest
from toy import Bag, double

from annchain import Plan, PlanError, PlanStep, implementation, step
from annchain._step import bind
from annchain.fields.utils import EVERY_MEMBER, field_is_under


@step("tests:total_each", default="numpy", reads={"bags": [["a"]]}, writes={"bags": [["total"]]})
def total_each(bags: list[Bag]):
    """The total of ``a`` into ``total``, for every member."""


@implementation(total_each, name="numpy", accepts={"bags": {("a",): "annchain:numpy"}}, produces={})
def _total_each(bags):
    for b in bags:
        b["total",] = np.asarray([b["a",].sum()])


@step("tests:stack", default="numpy", reads={"bags": [["a"]]}, outputs={"stacked": (Bag, [["a"]])})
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


def test_a_member_field_must_be_on_every_member():
    with pytest.raises(PlanError, match=r"reads \['\[1, a\]'\] of 'bags'"):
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


@step("tests:total_first", default="numpy", reads={"bags": [["a"]]}, writes={"bags": [["total"]]})
def total_first(bags: list[Bag]):
    """Declares ``total`` of every member, writes only the first."""


@implementation(total_first, name="numpy", accepts={}, produces={})
def _total_first(bags):
    bags[0]["total",] = np.ones(1)


def test_a_member_field_written_on_one_member_is_refused():
    with pytest.raises(ValueError, match=r"did not write \['\[1, total\]'\]"):
        total_first([Bag({("a",): np.ones(2)}), Bag({("a",): np.ones(2)})])


def test_a_member_named_star_is_one_member():
    assert field_is_under((0, "a"), (EVERY_MEMBER, "a"))
    assert not field_is_under((0, "a"), ("*", "a"))


@step("tests:copy_each", default="numpy", reads={"bags": ["src"]}, writes={"bags": ["out"]})
def copy_each(bags: list[Bag], *, src, out):
    """``src`` into ``out``, for every member."""


@implementation(copy_each, name="numpy", accepts={}, produces={})
def _copy_each(bags, *, src, out):
    for b in bags:
        b[out] = b[src].copy()


def test_a_collection_step_is_written_and_shown_as_given():
    step = PlanStep(copy_each, inputs={"bags": "bags"}, src=["a"], out=["b"])
    written = step.to_dict()
    assert {k: written[k] for k in ("src", "out")} == {"src": ["a"], "out": ["b"]}
    again = bind(copy_each, {k: written[k] for k in ("src", "out")})
    assert again.reads == bind(copy_each, step.params).reads == {"bags": ((EVERY_MEMBER, "a"),)}
    assert again.to_json()["writes"] == {"bags": [["*", "b"]]}
    assert bind(total_each, {}).to_json()["reads"] == {"bags": [["*", "a"]]}


@step("tests:spread", default="numpy", reads={"bag": ["src"], "bags": ["src"]})
def spread(bag: Bag, bags: list[Bag], *, src):
    """``src`` of one bag and of a list of them: one parameter naming fields of two types."""


@implementation(spread, name="numpy", accepts={}, produces={})
def _spread(bag, bags, *, src):
    pass


def test_a_parameter_names_fields_of_one_type():
    with pytest.raises(TypeError, match="src names fields of two types"):
        bind(spread, {"src": ["a"]})
