import numpy as np
import pytest
from toy import Bag, double

from annchain import Plan, PlanError, PlanStep, implementation, step
from annchain._step import bind
from annchain.fields import CollectionHandler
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


@step("tests:total_first", default="numpy", reads={"bags": [["a"]]}, writes={"bags": [["total"]]})
def total_first(bags: list[Bag]):
    """Declares ``total`` of every member, writes only the first."""


@implementation(total_first, name="numpy", accepts={}, produces={})
def _total_first(bags):
    bags[0]["total",] = np.ones(1)


def test_a_member_named_star_is_one_member():
    assert field_is_under((0, "a"), (EVERY_MEMBER, "a"))
    assert not field_is_under((0, "a"), ("*", "a"))


@step("tests:copy_each", default="numpy", reads={"bags": ["src"]}, writes={"bags": ["out"]})
def copy_each(bags: list[Bag], *, src, out):
    """``src`` into ``out``, for every member."""


@implementation(copy_each, name="numpy", accepts={}, produces={})
def _copy_each(bags, *, src, out):
    assert (src, out) == (("total",), ("t",))  # a member's fields: the planner knows they are every member's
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


def test_the_planner_follows_member_fields():
    bags = [Bag({("a",): np.ones(2)})]
    each = {"step": total_each, "inputs": {"bags": "bags"}}
    Plan({"bags": bags}, [each, {"step": copy_each, "inputs": {"bags": "bags"}, "src": ["total"], "out": ["t"]}]).run()
    assert ("t",) in bags[0]  # what was written to every member is read of every member


def one(a=1.0):
    return Bag({("a",): np.full(2, a)})


@pytest.mark.parametrize(
    ("do", "error", "message"),
    [
        (lambda: total_each([one(), Bag({("z",): np.ones(2)})]), PlanError, r"reads \['\[1, a\]'\] of 'bags'"),
        (lambda: total_each([]), PlanError, r"reads \['\[\*, a\]'\] of 'bags'"),
        (lambda: double([one()], src=["a"], out=["b"]), PlanError, "'bag' is of type list; the step takes tests:bag"),
        (
            lambda: Plan({"bags": [one()]}, [{"step": total_each, "inputs": {"bags": "bags"}}] * 2).check(),
            PlanError,
            r"would overwrite \['\[\*, total\]'\]",
        ),
        (lambda: total_first([one(), one()]), ValueError, r"did not write \['\[1, total\]'\]"),
        (lambda: bind(spread, {"src": ["a"]}), TypeError, "src names fields of two types"),
        (lambda: CollectionHandler(list, int).parse(["a"]), TypeError, "int has no registered fields"),
        (lambda: CollectionHandler(list, Bag).select([Bag()], [(0, "a")]), KeyError, r"\[0\] has no \['\[a\]'\]"),
    ],
    ids=[
        "a field missing on one member",
        "a field of an empty collection",
        "a collection for one value",
        "a field written twice",
        "a field written on one member",
        "one parameter for two types",
        "a member type without fields",
        "a selection missing on a member",
    ],
)
def test_a_collection_mistake_is_refused(do, error, message):
    with pytest.raises(error, match=message):
        do()
