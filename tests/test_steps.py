from typing import Any

import numpy as np
import pytest
import scipy.sparse as sp
from toy import Bag, BagPaths, double, load

import annchain
from annchain import InputPaths, PlanError, implementation, register_form, register_type, step
from annchain.fields import ALL_FIELDS, Field, same_fields_as


class SubBag(Bag):
    """Of the registered type of Bag."""


def test_a_step_is_found_by_name():
    assert annchain.get_step("tests:double") is double and "tests:double" in annchain.installed_steps()
    assert double.describe({"src": ["a"], "out": ["b"]}, impl="numpy")["impl"] == "numpy"


def test_a_description_has_the_keys_its_type_declares():
    described = load.describe()
    assert described.keys() == annchain.StepDescription.__annotations__.keys()
    for output in described["outputs"].values():
        assert output.keys() == annchain.OutputDescription.__annotations__.keys()


def test_a_direct_call_adds_the_written_field(bag):
    double(bag, src=["a"], out=["b"])
    np.testing.assert_array_equal(bag["b",], [0, 2, 4])
    double(sub := SubBag(bag), src=["a"], out=["c"])
    assert ("c",) in sub


def test_a_direct_call_takes_each_input_once(bag):
    with pytest.raises(TypeError, match=r"takes the inputs \['bag'\] positionally, got 2 arguments"):
        double(bag, bag, src=["a"], out=["b"])
    with pytest.raises(TypeError, match=r"needs the inputs \['bag'\]"):
        double(src=["a"], out=["b"])


def test_a_step_body_is_only_a_contract():
    with pytest.raises(TypeError, match="a step is a contract"):

        @step("tests:with_body", default="x")
        def with_body(bag: Bag):
            return 1


def _unannotated(bag): ...


def _union(bag: Bag | int): ...


def _later(bag: "NotImportedYet"): ...  # type: ignore[name-defined]  # noqa: F821


def test_a_parameter_typed_as_fields_is_parsed_without_being_read(bag):
    @step("tests:typed_fields", default="x", reads={"bag": ["src"]})
    def typed(bag: Bag, *, src: Field, also: list[Field], one: Field | None = None, keys: tuple[str, ...] = ()): ...

    seen = []
    implementation(typed, name="x", accepts={}, produces={})(
        lambda bag, *, src, also, one, keys: seen.append((also, one, keys))
    )
    typed(bag, src=["a"], also=[["m", "x"]], one=["a"], keys=["k"])
    assert seen == [((("m", "x"),), ["a"], ["k"])]  # a field not read stays as given
    assert typed.describe({"src": ["a"], "also": [["m", "x"]]})["reads"] == {"bag": [["a"]]}
    with pytest.raises(TypeError, match=r"also is a list of fields, got 'a'"):
        typed.describe({"src": ["a"], "also": "a"})

    @step("tests:two_types", default="x")
    def two(bag: Bag, files: BagPaths, *, also: list[Field]): ...

    implementation(two, name="x", accepts={}, produces={})(lambda bag, files, *, also: None)
    with pytest.raises(TypeError, match=r"also is typed as fields, of inputs of two types; list it in reads or writes"):
        two.describe({"also": [["a"]]})


@pytest.mark.parametrize(
    "register",
    [
        lambda: step("double", default="x"),
        lambda: register_type(SubBag, name="subbag"),
        lambda: register_form("dense", lambda value: True),
    ],
    ids=["step", "type", "form"],
)
def test_names_are_namespaced(register):
    with pytest.raises(ValueError, match="namespaced"):
        register()


def test_an_implementation_takes_the_step_parameters_without_defaults():
    @step("tests:defaults", default="x")
    def defaults(bag: Bag, *, k: int = 1): ...

    with pytest.raises(TypeError, match="must take the step's parameters"):
        implementation(defaults, name="x", accepts={}, produces={})(lambda bag, *, j: None)
    with pytest.raises(TypeError, match="repeats defaults"):
        implementation(defaults, name="x", accepts={}, produces={})(lambda bag, *, k=1: None)


def test_an_implementation_is_chosen_by_name_else_the_step_default():
    @step("tests:undecided", default="b", writes={"bag": [["n"]]})
    def undecided(bag: Bag): ...

    def fill(value):
        return lambda bag: bag.__setitem__(("n",), np.full(1, value))

    for name, value in (("a", 0), ("b", 1), ("c", 2)):
        implementation(undecided, name=name, accepts={}, produces={})(fill(value))
    undecided(b := Bag())
    assert b["n",][0] == 1
    undecided(b := Bag(), impl="c")
    assert b["n",][0] == 2
    with pytest.raises(ValueError, match="unknown implementation 'gpu'"):
        undecided(Bag(), impl="gpu")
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
        ({"bag": lambda p: {"src": "annchain:numpy"}}, r"'bag' is a callable; only the whole accepts may be one"),
        ({"bag": {"src": ()}}, r"accepts bag\.'src' must be one or more form IDs"),
        ({"n": {("a",): "annchain:numpy"}}, r"accepts 'n' has no fields; give its forms directly"),
    ],
)
def test_invalid_forms_fail_when_bound(accepts, message):
    @step("tests:bad_forms", default="x", reads={"bag": ["src"]})
    def bad(bag: Bag, n: int, *, src): ...

    implementation(bad, name="x", accepts=accepts, produces={})(lambda bag, n, *, src: None)
    with pytest.raises((TypeError, ValueError), match=message):
        bad.describe({"src": ["a"]})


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


WRITES = {"reads": {"bag": [["a"]]}, "writes": {"bag": [["out"]]}}
OUT_K = {"outputs": {"out": (Bag, [["k"]])}}


@pytest.mark.parametrize(
    ("declared", "produces", "body", "message"),
    [
        (WRITES, {"bag": "annchain:numpy"}, lambda bag: (bag.pop(("a",)), bag.__setitem__(("out",), 1)), "removed"),
        (WRITES, {}, lambda bag: bag.update({("a",): np.zeros(3), ("out",): np.ones(3)}), "replaced"),
        (
            WRITES,
            {},
            lambda bag: bag.__setitem__(("c",), 0),
            r"wrote undeclared \['\[c\]'\], did not write \['\[out\]'\]",
        ),
        (WRITES, {}, lambda bag: None, r"did not write \['\[out\]'\]"),
        (
            WRITES,
            {"bag": "annchain:numpy"},
            lambda bag: bag.__setitem__(("out",), [1]),
            r"bag\[out\] is list, expected",
        ),
        (
            OUT_K,
            {"out": {("k",): "annchain:dask-numpy"}},
            lambda bag: Bag({("k",): np.ones(1)}),
            r"out\[k\] is annchain:numpy, expected \('annchain:dask-numpy',\)",
        ),
        (OUT_K, {}, lambda bag: Bag({("j",): np.ones(1)}), r"has \['\[j\]'\] undeclared, lacks \['\[k\]'\]"),
        ({}, {}, lambda bag: 3, r"returned a int; it declares no new outputs"),
        ({"outputs": {"x": int, "y": int}}, {}, lambda bag: {"x": 1}, r"returned the outputs \['x'\]; it declares"),
        ({"outputs": {"n": int}}, {}, lambda bag: "3", r"output 'n' is declared int, got str"),
    ],
    ids=[
        "removes a field",
        "replaces a field",
        "writes another field",
        "writes nothing",
        "writes another form",
        "makes another form",
        "makes other fields",
        "returns a value it does not declare",
        "returns fewer outputs",
        "returns another class",
    ],
)
def test_what_an_implementation_does_is_checked(bag, declared, produces, body, message, request):
    @step(f"tests:{request.node.callspec.id.replace(' ', '_')}", default="x", **declared)
    def misbehave(bag: Bag): ...

    implementation(misbehave, name="x", accepts={}, produces=produces)(body)
    with pytest.raises((ValueError, TypeError), match=message):
        misbehave(bag)
    assert set(bag) == {("a",), ("m", "x")}


def test_an_input_of_the_wrong_form_is_refused_before_the_step_runs():
    with pytest.raises(PlanError, match=r"'bag'\[a\] is annchain:scipy-csr, expected \('annchain:numpy',\)"):
        double(Bag({("a",): sp.csr_matrix(np.ones((2, 2)))}), src=["a"], out=["b"])


def test_declaration_resolves_parameters_and_templates():
    @step("tests:templates", default="x", reads={"bag": [ALL_FIELDS]}, writes={"bag": ["out", ["{out[0]}", "info"]]})
    def templates(bag: Bag, *, out): ...

    implementation(templates, name="x", accepts={}, produces={})(lambda bag, *, out: None)
    shown = templates.describe({"out": ["pca"]})
    assert (shown["reads"], shown["writes"]) == ({"bag": [[]]}, {"bag": [["pca"], ["pca", "info"]]})
    with pytest.raises(TypeError, match="needs the parameters"):
        templates.describe()
    with pytest.raises(TypeError, match="takes no parameter"):
        templates.describe({"out": ["x"], "typo": 1})


def test_the_check_runs_before_fields_are_formatted_with_the_parameters():
    def nonempty(p):
        if len(p["keys"]) == 0:
            raise ValueError("keys is empty")

    @step("tests:formatted", default="x", reads={"bag": [["{keys[0]}"]]}, validate_params=nonempty)
    def formatted(bag: Bag, *, keys: tuple[str, ...]): ...

    implementation(formatted, name="x", accepts={}, produces={})(lambda bag, *, keys: None)
    with pytest.raises(ValueError, match="keys is empty"):
        formatted.describe({"keys": ()})


def _takes_bag(bag: Bag): ...


def _takes_int(x: int): ...


def _takes_files(source: BagPaths): ...


def _takes_plain_paths(source: InputPaths): ...


class Sealed(dict):
    """A bag no step may change: its handler has no ``put``."""


class SealedFieldHandler:
    def parse(self, f):
        return tuple(f)

    def fields(self, value):
        return dict(value)

    def select(self, value, fields):
        return value


register_type(Sealed, name="tests:sealed", handler=SealedFieldHandler())


def _takes_sealed(sealed: Sealed): ...


@pytest.mark.parametrize(
    ("declare_it", "message"),
    [
        (lambda: step("tests:unannotated", default="y")(_unannotated), "positional parameter with a type"),
        (
            lambda: step("tests:union", default="y", reads={"bag": [["a"]]})(_union),
            "Bag | int has no registered fields",
        ),
        (lambda: step("tests:later", default="y")(_later), "cannot evaluate its annotations"),
        (
            lambda: step("tests:opaque_reads", default="y", reads={"x": [["f"]]})(_takes_int),
            "int has no registered fields; is the package that registers it installed",
        ),
        (
            lambda: step("tests:to_files", default="y", writes={"source": [["a"]]})(_takes_files),
            r"writes names \['source'\], whose types are read-only",
        ),
        (
            lambda: step("tests:to_sealed", default="y", writes={"sealed": [["a"]]})(_takes_sealed),
            r"writes names \['sealed'\], whose types are read-only",
        ),
        (lambda: step("tests:no_fields", default="y", outputs={"out": Bag})(_takes_bag), r"give \(class, fields\)"),
        (
            lambda: step("tests:plain_copy", default="y", outputs={"bag": (Bag, same_fields_as("source"))})(
                _takes_plain_paths
            ),
            r"'bag' is same_fields_as\('source'\), but InputPaths has no fields; give \(class, \[ALL_FIELDS\]\)",
        ),
        (
            lambda: step("tests:opaque_fields", default="y", outputs={"n": (int, [["k"]])})(_takes_bag),
            "int, which has no fields",
        ),
        (
            lambda: step("tests:reserved", default="y")(lambda bag, *, impl: None),
            r"\['impl'\] name what a plan step binds",
        ),
        (
            lambda: step("tests:reserved_input", default="y")(lambda impl, *, n: None),
            r"reserved_input.: \[.impl.\] name what a plan step binds",
        ),
        (
            lambda: step("tests:reads_no_input", default="y", reads={"bg": []})(_takes_bag),
            r"reads names \['bg'\], which are not inputs",
        ),
        (
            lambda: step("tests:output_is_input", default="y", outputs={"bag": Bag})(_takes_bag),
            r"output 'bag' is an input; add fields to an input with writes=",
        ),
        (
            lambda: step("tests:copy_of_no_input", default="y", outputs={"o": same_fields_as("bg")})(_takes_bag),
            r"output 'o' is same_fields_as\('bg'\), which is not an input",
        ),
        (
            lambda: implementation(_takes_bag, name="y", accepts={}, produces={}),  # type: ignore[arg-type]
            r"is not declared with @annchain\.step",
        ),
        (
            lambda: step("tests:reads_no_param", default="y", reads={"bag": ["nope"]})(_takes_bag),
            r"reads names 'nope', which is not a parameter",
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


def test_a_step_with_no_implementation_says_so():
    @step("tests:unimplemented", default="x")
    def unimplemented(bag: Bag): ...

    with pytest.raises(ValueError, match="tests:unimplemented: its default implementation 'x' is not registered"):
        unimplemented.describe()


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

    for register in (declare, lambda: add("tests:again"), form, lambda: register_type(Again, name="tests:a")):
        register()
        with pytest.raises(ValueError, match="already registered"):
            register()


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
        copy_a.describe()
