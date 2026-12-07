from typing import Any

import numpy as np
import pytest
import scipy.sparse as sp
from toy import Bag, BagPaths, double

from annchain import PlanError, get_step, implementation, register_form, register_type, step
from annchain._step import bind
from annchain.fields import ALL_FIELDS, same_fields_as


def test_a_direct_call_adds_the_written_field(bag):
    double(bag, src=["a"], out=["b"])
    np.testing.assert_array_equal(bag["b",], [0, 2, 4])


def test_a_step_body_is_only_a_contract():
    with pytest.raises(TypeError, match="a step is a contract"):

        @step("tests:with_body", default="x")
        def with_body(bag: Bag):
            return 1


def _unannotated(bag): ...


def _union(bag: Bag | int): ...


def _later(bag: "NotImportedYet"): ...  # type: ignore[name-defined]  # noqa: F821


@pytest.mark.parametrize(
    ("fn", "reads", "message"),
    [
        (_unannotated, None, "positional parameter with a type"),
        (_union, {"bag": [["a"]]}, "Bag | int has no registered fields"),
        (_later, None, "cannot evaluate its annotations"),
    ],
)
def test_inputs_have_an_evaluable_type_checked_when_the_step_is_used(fn, reads, message):
    s = step(f"tests:{fn.__name__}", default="x", reads=reads)(fn)
    implementation(s, name="x", accepts={}, produces={})(lambda bag: None)
    with pytest.raises(TypeError, match=message):
        bind(s, {})


def test_step_names_are_namespaced():
    with pytest.raises(ValueError, match="namespaced"):
        step("double", default="x")


def test_reading_fields_of_an_opaque_input_names_the_missing_registration():
    @step("tests:opaque_reads", default="x", reads={"x": ["f"]})
    def opaque(x: int, *, f): ...

    implementation(opaque, name="x", accepts={}, produces={})(lambda x, *, f: None)
    with pytest.raises(TypeError, match="int has no registered fields; is the package that registers it installed"):
        bind(opaque, {"f": ["a"]})


def test_a_step_adds_no_fields_to_files():
    @step("tests:to_files", default="x", writes={"source": [["a"]]})
    def to_files(source: BagPaths): ...

    implementation(to_files, name="x", accepts={}, produces={})(lambda source: None)
    with pytest.raises(TypeError, match=r"writes names \['source'\], which are paths"):
        bind(to_files, {})


def test_a_new_output_of_a_fielded_type_lists_its_fields():
    @step("tests:no_fields", default="x", outputs={"out": Bag})
    def no_fields(bag: Bag): ...

    implementation(no_fields, name="x", accepts={}, produces={})(lambda bag: None)
    with pytest.raises(TypeError, match=r"give \(class, fields\)"):
        bind(no_fields, {})


def test_an_implementation_takes_the_step_parameters_without_defaults():
    @step("tests:defaults", default="x")
    def defaults(bag: Bag, *, k: int = 1): ...

    with pytest.raises(TypeError, match="must take the step's parameters"):
        implementation(defaults, name="x", accepts={}, produces={})(lambda bag, *, j: None)
    with pytest.raises(TypeError, match="repeats defaults"):
        implementation(defaults, name="x", accepts={}, produces={})(lambda bag, *, k=1: None)


def test_an_implementation_is_chosen_by_name(bag):
    @step("tests:two_ways", default="ones", writes={"bag": [["n"]]})
    def two_ways(bag: Bag): ...

    implementation(two_ways, name="ones", accepts={}, produces={})(lambda bag: bag.__setitem__(("n",), np.ones(1)))
    implementation(two_ways, name="zeros", accepts={}, produces={})(lambda bag: bag.__setitem__(("n",), np.zeros(1)))
    two_ways(b := Bag(), impl="zeros")
    assert b["n",][0] == 0
    two_ways(b := Bag(), impl="ones")
    assert b["n",][0] == 1
    with pytest.raises(ValueError, match="unknown implementation 'gpu'"):
        two_ways(Bag(), impl="gpu")


def test_without_impl_the_step_default_runs_whatever_else_is_registered():
    @step("tests:undecided", default="b", writes={"bag": [["n"]]})
    def undecided(bag: Bag): ...

    def fill(value):
        return lambda bag: bag.__setitem__(("n",), np.full(1, value))

    for name, value in (("a", 0), ("b", 1), ("c", 2)):
        implementation(undecided, name=name, accepts={}, produces={})(fill(value))
    undecided(b := Bag())
    assert b["n",][0] == 1
    with pytest.raises(TypeError, match="default"):

        @step("tests:no_default")
        def no_default(bag: Bag): ...


@pytest.mark.parametrize(
    ("accepts", "message"),
    [
        ({"other": "annchain:numpy"}, "unknown accepts ports"),
        ({"bag": {"typo": "annchain:numpy"}}, "unknown accepts field parameter 'typo'"),
        ({"bag": {"src": "tests:unknown"}}, "unknown form IDs"),
        ({"bag": {("z",): "annchain:numpy"}}, "outside the step contract"),
        ({"bag": {"src": "annchain:numpy", ("a",): "annchain:scipy-csr"}}, "conflicting forms"),
        ({"bag": {"src": "annchain:numpy", ("a", "x"): "annchain:scipy-csr"}}, r"no form for 'bag'\.\[a, x\]"),
        (["annchain:numpy"], "maps inputs to forms"),
    ],
)
def test_invalid_forms_fail_when_bound(accepts, message):
    @step("tests:bad_forms", default="x", reads={"bag": ["src"]})
    def bad(bag: Bag, *, src): ...

    implementation(bad, name="x", accepts=accepts, produces={})(lambda bag, *, src: None)
    with pytest.raises((TypeError, ValueError), match=message):
        bind(bad, {"src": ["a"]})


def test_the_step_gets_only_its_reads_read_only(bag):
    @step("tests:peek", default="x", reads={"bag": ["src"]})
    def peek(bag: Bag, *, src): ...

    @implementation(peek, name="x", accepts={}, produces={})
    def _(bag, *, src):
        assert set(bag) == {src}
        with pytest.raises(ValueError, match="read-only"):
            bag[src][0] = 9

    peek(bag, src=["a"])
    assert bag["a",].flags.writeable


def test_a_prefix_reads_every_field_under_it(bag):
    bag["m", "y"] = np.zeros(3)

    @step("tests:prefix", default="x", reads={"bag": [["m"]]})
    def prefix(bag: Bag): ...

    seen = []
    implementation(prefix, name="x", accepts={}, produces={})(lambda bag: seen.append(set(bag)))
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
def test_what_a_step_does_to_its_input_is_checked(bag, body, message, request):
    @step(f"tests:{request.node.name}", default="x", reads={"bag": [["a"]]}, writes={"bag": [["out"]]})
    def misbehave(bag: Bag): ...

    implementation(misbehave, name="x", accepts={}, produces={"bag": "annchain:numpy"})(body)
    with pytest.raises((ValueError, TypeError), match=message):
        misbehave(bag)
    assert set(bag) == {("a",), ("m", "x")}


def test_an_input_of_the_wrong_form_is_refused_before_the_step_runs():
    with pytest.raises(PlanError, match=r"'bag'\[a\] is annchain:scipy-csr, expected \('annchain:numpy',\)"):
        double(Bag({("a",): sp.csr_matrix(np.ones((2, 2)))}), src=["a"], out=["b"])


def test_new_outputs_are_checked(bag):
    @step("tests:make", default="x", outputs={"out": (Bag, [["k"]]), "copy": same_fields_as("bag"), "n": int})
    def make(bag: Bag): ...

    @implementation(make, name="x", accepts={}, produces={"out": {("k",): "annchain:dask-numpy"}})
    def _(bag):
        return {"out": Bag({("k",): np.ones(1)}), "copy": Bag(bag), "n": 3}

    with pytest.raises(TypeError, match=r"out\[k\] is annchain:numpy, expected \('annchain:dask-numpy',\)"):
        make(bag)

    @step("tests:make_wrong", default="x", outputs={"out": (Bag, [["k"]])})
    def make_wrong(bag: Bag): ...

    implementation(make_wrong, name="x", accepts={}, produces={})(lambda bag: Bag({("j",): np.ones(1)}))
    with pytest.raises(ValueError, match=r"has \['\[j\]'\] undeclared, lacks \['\[k\]'\]"):
        make_wrong(bag)


def test_declaration_resolves_parameters_and_templates():
    @step("tests:templates", default="x", reads={"bag": [ALL_FIELDS]}, writes={"bag": ["out", ["{out[0]}", "info"]]})
    def templates(bag: Bag, *, out): ...

    implementation(templates, name="x", accepts={}, produces={})(lambda bag, *, out: None)
    decl = bind(templates, {"out": ["pca"]})
    assert decl.reads == {"bag": (ALL_FIELDS,)}
    assert decl.writes == {"bag": (("pca",), ("pca", "info"))}
    assert decl.to_json()["writes"] == {"bag": [["pca"], ["pca", "info"]]}
    with pytest.raises(TypeError, match="needs the parameters"):
        bind(templates, {})
    with pytest.raises(TypeError, match="takes no parameter"):
        bind(templates, {"out": ["x"], "typo": 1})


def test_the_check_runs_before_fields_are_formatted_with_the_parameters():
    def nonempty(p):
        if len(p["keys"]) == 0:
            raise ValueError("keys is empty")

    @step("tests:formatted", default="x", reads={"bag": [["{keys[0]}"]]}, check=nonempty)
    def formatted(bag: Bag, *, keys: tuple[str, ...]): ...

    implementation(formatted, name="x", accepts={}, produces={})(lambda bag, *, keys: None)
    with pytest.raises(ValueError, match="keys is empty"):
        bind(formatted, {"keys": ()})


def _takes_bag(bag: Bag): ...


@pytest.mark.parametrize(
    ("declare_it", "message"),
    [
        (
            lambda: step("tests:opaque_fields", default="y", outputs={"n": (int, [["k"]])})(_takes_bag),
            "int, which has no fields",
        ),
        (
            lambda: step("tests:reserved", default="y")(lambda bag, *, impl: None),
            r"\['impl'\] name what a plan step binds",
        ),
        (lambda: implementation(double, name="y", accepts={}, produces={})(lambda b: None), r"\(bag, \*, src, out\)"),
        (
            lambda: step("tests:computed", default="y", reads={"bag": [lambda p: [["a"]]]})(_takes_bag),
            r"reads names fields by parameter names, template lists or ALL_FIELDS, not <function",
        ),
    ],
)
def test_a_declaration_is_checked(declare_it, message):
    with pytest.raises(TypeError, match=message):
        _ = declare_it().inputs


def test_forms_are_checked_only_on_the_fields_read():
    @step("tests:sum_a", default="x", reads={"bag": [["a"]]}, writes={"bag": [["s"]]})
    def sum_a(bag: Bag): ...

    implementation(sum_a, name="x", accepts={"bag": "annchain:numpy"}, produces={})(
        lambda bag: bag.__setitem__(("s",), 1)
    )
    bag = Bag({("a",): np.ones(2), ("m",): sp.csr_matrix(np.ones((2, 2)))})
    sum_a(bag)
    assert bag["s",] == 1


def test_a_form_is_not_redefined_by_another_function():
    with pytest.raises(ValueError, match="form 'annchain:numpy' is already registered"):
        register_form("annchain:numpy", lambda value: True)


def test_a_step_with_no_implementation_says_so():
    @step("tests:unimplemented", default="x")
    def unimplemented(bag: Bag): ...

    with pytest.raises(ValueError, match="tests:unimplemented: its default implementation 'x' is not registered"):
        unimplemented.implementation()


def test_a_name_is_registered_once_even_by_the_same_definition():
    def declare():
        @step("tests:again", default="x")
        def again(bag: Bag): ...

        return again

    def add(s):
        implementation(s, name="x", accepts={}, produces={})(lambda bag: None)

    def form():
        register_form("tests:again", lambda value: True)

    class Again: ...

    for register in (declare, lambda: add(get_step("tests:again")), form, lambda: register_type(Again, name="tests:a")):
        register()
        with pytest.raises(ValueError, match="already registered"):
            register()


def test_a_second_function_of_the_same_name_does_not_replace_the_first():
    @step("tests:twice", default="x")
    def twice(bag: Bag): ...

    @implementation(twice, name="x", accepts={}, produces={})
    def _(bag): ...

    with pytest.raises(ValueError, match="implementation 'x' is already registered"):

        @implementation(twice, name="x", accepts={}, produces={})
        def _(bag): ...

    register_form("tests:twice", lambda value: True)
    with pytest.raises(ValueError, match="form 'tests:twice' is already registered"):
        register_form("tests:twice", lambda value: False)
    with pytest.raises(ValueError, match="step 'tests:twice' is already registered"):

        @step("tests:twice", default="py")
        def twice(bag: Bag): ...


def test_a_type_name_names_one_class():
    class One: ...

    class Other: ...

    register_type(One, name="tests:one")
    with pytest.raises(ValueError, match="'tests:one' already names .*One"):
        register_type(Other, name="tests:one")


def test_an_input_annotated_any_takes_anything():
    @step("tests:anything", default="py", outputs={"same": object})
    def anything(x: Any): ...

    implementation(anything, name="py", accepts={}, produces={})(lambda x: x)
    assert anything(3) == 3


def test_produces_for_a_copy_names_only_fields_it_copies():
    @step("tests:copy_a", default="x", reads={"bag": [["a"]]}, outputs={"c": same_fields_as("bag")})
    def copy_a(bag: Bag): ...

    implementation(copy_a, name="x", accepts={}, produces={"c": {("zzz",): "annchain:numpy"}})(lambda bag: None)
    with pytest.raises(ValueError, match=r"produces 'c'\.\[zzz\] is outside the step contract"):
        bind(copy_a, {})
