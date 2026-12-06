import numpy as np
import pytest
import scipy.sparse as sp
from toy import Bag, double

from annchain import ALL, ANY, PlanError, declare, implementation, same_as, step
from annchain.types import DASK_NUMPY, NUMPY, SCIPY_CSR


def test_a_direct_call_adds_the_written_field(bag):
    double(bag, src=["a"], out=["b"])
    np.testing.assert_array_equal(bag["b",], [0, 2, 4])


def test_a_step_body_is_only_a_contract():
    with pytest.raises(TypeError, match="a step is a contract"):

        @step("tests:with_body")
        def with_body(bag: Bag):
            return 1


def test_inputs_have_an_evaluable_type_checked_when_the_step_is_used():
    @step("tests:unannotated")
    def unannotated(bag): ...

    @step("tests:union", reads={"bag": [["a"]]})
    def union(bag: Bag | int): ...

    @step("tests:later")
    def later(bag: "NotImportedYet"): ...  # type: ignore[name-defined]  # noqa: F821

    for s, message in [
        (unannotated, "positional parameter with a type"),
        (union, "Bag | int has no registered fields"),
        (later, "cannot evaluate its annotations"),
    ]:
        implementation(s, name="x", accepts=ANY, produces=ANY)(lambda bag: None)
        with pytest.raises(TypeError, match=message):
            declare(s, {})


def test_step_names_are_namespaced():
    with pytest.raises(ValueError, match="namespaced"):
        step("double")


def test_reading_fields_of_an_opaque_input_names_the_missing_registration():
    @step("tests:opaque_reads", reads={"x": ["f"]})
    def opaque(x: int, *, f): ...

    implementation(opaque, name="x", accepts=ANY, produces=ANY)(lambda x, *, f: None)
    with pytest.raises(TypeError, match="int has no registered fields; is the package that registers it installed"):
        declare(opaque, {"f": ["a"]})


def test_a_new_output_of_a_fielded_type_lists_its_fields():
    @step("tests:no_fields", outputs={"out": Bag})
    def no_fields(bag: Bag): ...

    implementation(no_fields, name="x", accepts=ANY, produces=ANY)(lambda bag: None)
    with pytest.raises(TypeError, match=r"give \(class, fields\)"):
        declare(no_fields, {})


def test_an_implementation_takes_the_step_parameters_without_defaults():
    @step("tests:defaults")
    def defaults(bag: Bag, *, k: int = 1): ...

    with pytest.raises(TypeError, match="must take the step's parameters"):
        implementation(defaults, name="x", accepts=ANY, produces=ANY)(lambda bag, *, j: None)
    with pytest.raises(TypeError, match="repeats defaults"):
        implementation(defaults, name="x", accepts=ANY, produces=ANY)(lambda bag, *, k=1: None)


def test_an_implementation_is_chosen_by_name_default_or_as_the_only_one(bag):
    @step("tests:two_ways", writes={"bag": [["n"]]}, default="ones")
    def two_ways(bag: Bag): ...

    implementation(two_ways, name="ones", accepts=ANY, produces=ANY)(lambda bag: bag.__setitem__(("n",), np.ones(1)))
    implementation(two_ways, name="zeros", accepts=ANY, produces=ANY)(lambda bag: bag.__setitem__(("n",), np.zeros(1)))
    two_ways(b := Bag(), impl="zeros")
    assert b["n",][0] == 0
    two_ways(b := Bag())
    assert b["n",][0] == 1
    with pytest.raises(ValueError, match="unknown implementation 'gpu'"):
        two_ways(Bag(), impl="gpu")


def test_a_step_with_several_implementations_and_no_default_needs_impl():
    @step("tests:undecided")
    def undecided(bag: Bag): ...

    for name in ("a", "b"):
        implementation(undecided, name=name, accepts=ANY, produces=ANY)(lambda bag: None)
    with pytest.raises(PlanError, match="specify impl"):
        undecided(Bag())


@pytest.mark.parametrize(
    ("accepts", "message"),
    [
        ({"other": NUMPY}, "unknown accepts ports"),
        ({"bag": {"typo": NUMPY}}, "unknown accepts field parameter 'typo'"),
        ({"bag": {"src": "tests:unknown"}}, "unknown form IDs"),
        ({"bag": {("z",): NUMPY}}, "outside the step contract"),
        ({"bag": {"src": NUMPY, ("a",): SCIPY_CSR}}, "conflicting forms"),
        ([NUMPY], "is ANY or maps inputs"),
    ],
)
def test_invalid_forms_fail_when_bound(accepts, message):
    @step("tests:bad_forms", reads={"bag": ["src"]})
    def bad(bag: Bag, *, src): ...

    implementation(bad, name="x", accepts=accepts, produces=ANY)(lambda bag, *, src: None)
    with pytest.raises((TypeError, ValueError), match=message):
        declare(bad, {"src": ["a"]})


def test_the_step_gets_only_its_reads_read_only(bag):
    @step("tests:peek", reads={"bag": ["src"]})
    def peek(bag: Bag, *, src): ...

    @implementation(peek, name="x", accepts=ANY, produces=ANY)
    def _(bag, *, src):
        assert set(bag) == {src}
        with pytest.raises(ValueError, match="read-only"):
            bag[src][0] = 9

    peek(bag, src=["a"])
    assert bag["a",].flags.writeable


def test_a_prefix_reads_every_field_under_it(bag):
    bag["m", "y"] = np.zeros(3)

    @step("tests:prefix", reads={"bag": [["m"]]})
    def prefix(bag: Bag): ...

    seen = []
    implementation(prefix, name="x", accepts=ANY, produces=ANY)(lambda bag: seen.append(set(bag)))
    prefix(bag)
    assert seen == [{("m", "x"), ("m", "y")}]


@pytest.mark.parametrize(
    ("body", "message"),
    [
        (lambda bag: (bag.pop(("a",)), bag.__setitem__(("out",), np.ones(3))), "removed"),
        (lambda bag: bag.update({("a",): np.zeros(3), ("out",): np.ones(3)}), "replaced"),
        (
            lambda bag: bag.__setitem__(("c",), np.zeros(3)),
            r"wrote undeclared \['\[c\]'\], did not write \['\[out\]'\]",
        ),
        (lambda bag: None, r"did not write \['\[out\]'\]"),
        (lambda bag: bag.__setitem__(("out",), [1]), r"bag\[out\] is list, expected \('annchain:numpy',\)"),
    ],
)
def test_what_a_step_does_to_its_input_is_checked(bag, body, message):
    @step("tests:misbehave", reads={"bag": [["a"]]}, writes={"bag": [["out"]]})
    def misbehave(bag: Bag): ...

    implementation(misbehave, name="x", accepts=ANY, produces={"bag": NUMPY})(body)
    with pytest.raises((ValueError, TypeError), match=message):
        misbehave(bag)
    assert set(bag) == {("a",), ("m", "x")}


def test_an_input_of_the_wrong_form_is_refused_before_the_step_runs():
    with pytest.raises(PlanError, match=r"'bag'\[a\] is \('annchain:scipy-csr',\), expected \('annchain:numpy',\)"):
        double(Bag({("a",): sp.csr_matrix(np.ones((2, 2)))}), src=["a"], out=["b"])


def test_new_outputs_are_checked(bag):
    @step("tests:make", outputs={"out": (Bag, [["k"]]), "copy": same_as("bag"), "n": int})
    def make(bag: Bag): ...

    @implementation(make, name="x", accepts=ANY, produces={"n": ANY, "out": {("k",): DASK_NUMPY}})
    def _(bag):
        return {"out": Bag({("k",): np.ones(1)}), "copy": Bag(bag), "n": 3}

    with pytest.raises(TypeError, match=r"out\[k\] is ndarray, expected \('annchain:dask-numpy',\)"):
        make(bag)

    @step("tests:make_wrong", outputs={"out": (Bag, [["k"]])})
    def make_wrong(bag: Bag): ...

    implementation(make_wrong, name="x", accepts=ANY, produces=ANY)(lambda bag: Bag({("j",): np.ones(1)}))
    with pytest.raises(ValueError, match=r"has \['\[j\]'\] undeclared, lacks \['\[k\]'\]"):
        make_wrong(bag)


def test_declaration_resolves_parameters_and_templates():
    @step("tests:templates", reads={"bag": [ALL]}, writes={"bag": ["out", ["{out[0]}", "info"]]})
    def templates(bag: Bag, *, out): ...

    implementation(templates, name="x", accepts=ANY, produces=ANY)(lambda bag, *, out: None)
    decl = declare(templates, {"out": ["pca"]})
    assert decl.reads == {"bag": (ALL,)}
    assert decl.writes == {"bag": (("pca",), ("pca", "info"))}
    assert decl.to_json()["writes"] == {"bag": [["pca"], ["pca", "info"]]}
    with pytest.raises(TypeError, match="needs the parameters"):
        declare(templates, {})
    with pytest.raises(TypeError, match="takes no parameter"):
        declare(templates, {"out": ["x"], "typo": 1})


def test_the_check_runs_before_fields_are_formatted_with_the_parameters():
    def nonempty(p):
        if len(p["keys"]) == 0:
            raise ValueError("keys is empty")

    @step("tests:formatted", reads={"bag": [["{keys[0]}"]]}, check=nonempty)
    def formatted(bag: Bag, *, keys: tuple[str, ...]): ...

    implementation(formatted, name="x", accepts=ANY, produces=ANY)(lambda bag, *, keys: None)
    with pytest.raises(ValueError, match="keys is empty"):
        declare(formatted, {"keys": ()})


def _takes_bag(bag: Bag): ...


@pytest.mark.parametrize(
    ("declare_it", "message"),
    [
        (lambda: step("tests:opaque_fields", outputs={"n": (int, [["k"]])})(_takes_bag), "int, which has no fields"),
        (lambda: step("tests:reserved")(lambda bag, *, impl: None), r"\['impl'\] name what a plan step binds"),
        (lambda: implementation(double, name="y", accepts=ANY, produces=ANY)(lambda b: None), r"\(bag, \*, src, out\)"),
    ],
)
def test_a_declaration_is_checked(declare_it, message):
    with pytest.raises(TypeError, match=message):
        _ = declare_it().inputs


def test_forms_are_checked_only_on_the_fields_read():
    @step("tests:sum_a", reads={"bag": [["a"]]}, writes={"bag": [["s"]]})
    def sum_a(bag: Bag): ...

    implementation(sum_a, name="x", accepts={"bag": NUMPY}, produces=ANY)(lambda bag: bag.__setitem__(("s",), 1))
    bag = Bag({("a",): np.ones(2), ("m",): sp.csr_matrix(np.ones((2, 2)))})
    sum_a(bag)
    assert bag["s",] == 1
