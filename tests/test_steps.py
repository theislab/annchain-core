from typing import Any

import numpy as np
import pytest
import scipy.sparse as sp
from toy import Bag, BagPaths, double, expect, load

import annchain
from annchain import InputPaths, Plan, PlanError, register_form, register_type, step
from annchain.fields import ALL_FIELDS, Field, same_fields_as


class SubBag(Bag):
    """Of the registered type of Bag."""


def test_a_step_is_found_by_name():
    assert annchain.get_step("tests:double") is double and "tests:double" in annchain.installed_steps()
    assert double.bind({"src": ["a"], "out": ["b"]})["step"] == "tests:double"


def test_a_description_has_the_keys_its_type_declares():
    bound = load.bind()
    assert bound.keys() == annchain.BoundStepJSON.__annotations__.keys()
    for output in bound["outputs"].values():
        assert output.keys() == annchain.BoundOutputJSON.__annotations__.keys()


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


def _unannotated(bag): ...


def _union(bag: Bag | int): ...


def _later(bag: "NotImportedYet"): ...  # type: ignore[name-defined]  # noqa: F821


def test_a_parameter_typed_as_fields_is_parsed_without_being_read(bag):
    seen = []

    @step("tests:typed_fields", reads={"bag": ["src"]})
    def typed(bag: Bag, *, src: Field, also: list[Field], one: Field | None = None, keys: tuple[str, ...] = ()):
        seen.append((also, one, keys))

    typed(bag, src=["a"], also=[["m", "x"]], one=["a"], keys=["k"])
    assert seen == [((("m", "x"),), ["a"], ["k"])]  # a field not read stays as given
    assert typed.bind({"src": ["a"], "also": [["m", "x"]]})["reads"] == {"bag": [["a"]]}
    with pytest.raises(TypeError, match=r"also is a list of fields, got 'a'"):
        typed.bind({"src": ["a"], "also": "a"})

    @step("tests:two_types")
    def two(bag: Bag, files: BagPaths, *, also: list[Field]): ...

    with pytest.raises(TypeError, match=r"also is typed as fields, of inputs of two types; list it in reads or writes"):
        two.bind({"also": [["a"]]})


@pytest.mark.parametrize(
    "register",
    [
        lambda: step("double"),
        lambda: register_type(SubBag, name="subbag"),
        lambda: register_form("dense", lambda value: True),
    ],
    ids=["step", "type", "form"],
)
def test_names_are_namespaced(register):
    with pytest.raises(ValueError, match="namespaced"):
        register()


@pytest.mark.parametrize(
    ("made", "message"),
    [
        ({"bag": {("b",): "tests:unknown"}}, r"check: bag\[b\]: unknown form IDs \['tests:unknown'\]"),
        ({"bag": {("b",): ()}}, r"check: bag\[b\] must be one or more form IDs"),
        ({"other": {("b",): "annchain:numpy"}}, r"check gives forms of \['other'\], which the step does not write"),
        ({"bag": "annchain:numpy"}, r"check returns \{input or new output: \{field: forms\}\}"),
        (["annchain:numpy"], r"check returns \{input or new output: \{field: forms\}\}"),
    ],
)
def test_what_a_check_returns_is_checked(bag, made, message):
    @step("tests:says", writes={"bag": [["b"]]}, check=lambda params, inputs: made)
    def says(bag: Bag):
        bag["b",] = np.ones(3)

    with pytest.raises(PlanError, match=r"step 1 \(tests:says\): " + message):
        says(bag)


def test_a_check_gets_the_parameters_and_the_forms_read_and_runs_again_on_the_values(bag):
    seen = []

    @step("tests:looks", reads={"bag": ["src"]}, check=lambda params, inputs: seen.append((params, inputs)))
    def looks(bag: Bag, *, src, k: int = 1): ...

    looks(bag, src=["m"])
    assert seen == [({"src": ("m",), "k": 1}, {"bag": {("m", "x"): ("annchain:numpy",)}})] * 2  # planned, then run


def test_the_step_gets_only_its_reads_read_only(bag):
    @step("tests:peek", reads={"bag": ["src"]})
    def peek(bag: Bag, *, src):
        assert set(bag) == {src}
        with pytest.raises(ValueError, match="read-only"):
            bag[src][0] = 9

    peek(bag, src=["a"])
    assert bag["a",].flags.writeable


def test_a_prefix_reads_every_field_under_it(bag):
    bag["m", "y"] = np.zeros(3)

    seen = []

    @step("tests:prefix", reads={"bag": [["m"]]})
    def prefix(bag: Bag):
        seen.append(set(bag))

    prefix(bag)
    assert seen == [{("m", "x"), ("m", "y")}]


WRITES = {"reads": {"bag": [["a"]]}, "writes": {"bag": [["out"]]}}
OUT_K = {"outputs": {"out": (Bag, [["k"]])}}


@pytest.mark.parametrize(
    ("declared", "made", "body", "message"),
    [
        (
            WRITES,
            {"bag": {("out",): "annchain:numpy"}},
            lambda bag: (bag.pop(("a",)), bag.__setitem__(("out",), 1)),
            "removed",
        ),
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
            {"bag": {("out",): "annchain:numpy"}},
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
def test_what_a_step_does_is_checked(bag, declared, made, body, message, request):
    name = f"tests:{request.node.callspec.id.replace(' ', '_')}"

    @step(name, **declared, check=lambda params, inputs: made)
    def misbehave(bag: Bag):
        return body(bag)

    with pytest.raises((ValueError, TypeError), match=message):
        misbehave(bag)
    assert set(bag) == {("a",), ("m", "x")}


def test_an_input_of_the_wrong_form_is_refused_before_the_step_runs():
    with pytest.raises(
        PlanError, match=r"step 1 \(tests:double\): bag\[a\] is annchain:scipy-csr, expected annchain:numpy"
    ):
        double(Bag({("a",): sp.csr_matrix(np.ones((2, 2)))}), src=["a"], out=["b"])


def test_declaration_resolves_parameters_and_templates():
    @step("tests:templates", reads={"bag": [ALL_FIELDS]}, writes={"bag": ["out", ["{out[0]}", "info"]]})
    def templates(bag: Bag, *, out): ...

    shown = templates.bind({"out": ["pca"]})
    assert (shown["reads"], shown["writes"]) == ({"bag": [[]]}, {"bag": [["pca"], ["pca", "info"]]})
    with pytest.raises(TypeError, match="needs the parameters"):
        templates.bind()
    with pytest.raises(TypeError, match="takes no parameter"):
        templates.bind({"out": ["x"], "typo": 1})


def test_the_check_runs_before_fields_are_formatted_with_the_parameters():
    def nonempty(p):
        if len(p["keys"]) == 0:
            raise ValueError("keys is empty")

    @step("tests:formatted", reads={"bag": [["{keys[0]}"]]}, validate_params=nonempty)
    def formatted(bag: Bag, *, keys: tuple[str, ...]): ...

    with pytest.raises(ValueError, match="keys is empty"):
        formatted.bind({"keys": ()})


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
        (lambda: step("tests:unannotated")(_unannotated), "positional parameter with a type"),
        (
            lambda: step("tests:union", reads={"bag": [["a"]]})(_union),
            "Bag | int has no registered fields",
        ),
        (lambda: step("tests:later")(_later), "cannot evaluate its annotations"),
        (
            lambda: step("tests:opaque_reads", reads={"x": [["f"]]})(_takes_int),
            "int has no registered fields; is the package that registers it installed",
        ),
        (
            lambda: step("tests:to_files", writes={"source": [["a"]]})(_takes_files),
            r"writes names \['source'\], whose types are read-only",
        ),
        (
            lambda: step("tests:to_sealed", writes={"sealed": [["a"]]})(_takes_sealed),
            r"writes names \['sealed'\], whose types are read-only",
        ),
        (lambda: step("tests:no_fields", outputs={"out": Bag})(_takes_bag), r"give \(class, fields\)"),
        (
            lambda: step("tests:plain_copy", outputs={"bag": (Bag, same_fields_as("source"))})(_takes_plain_paths),
            r"'bag' is same_fields_as\('source'\), but InputPaths has no fields; give \(class, \[ALL_FIELDS\]\)",
        ),
        (
            lambda: step("tests:opaque_fields", outputs={"n": (int, [["k"]])})(_takes_bag),
            "int, which has no fields",
        ),
        (
            lambda: step("tests:reserved")(lambda bag, *, inputs: None),
            r"\['inputs'\] name what a plan step binds",
        ),
        (
            lambda: step("tests:reserved_input")(lambda step, *, n: None),
            r"reserved_input.: \[.step.\] name what a plan step binds",
        ),
        (
            lambda: step("tests:reads_no_input", reads={"bg": []})(_takes_bag),
            r"reads names \['bg'\], which are not inputs",
        ),
        (
            lambda: step("tests:output_is_input", outputs={"bag": Bag})(_takes_bag),
            r"output 'bag' is an input; add fields to an input with writes=",
        ),
        (
            lambda: step("tests:copy_of_no_input", outputs={"o": same_fields_as("bg")})(_takes_bag),
            r"output 'o' is same_fields_as\('bg'\), which is not an input",
        ),
        (
            lambda: annchain.get_step(_takes_bag),  # type: ignore[arg-type]
            r"is not declared with @annchain\.step",
        ),
        (
            lambda: step("tests:reads_no_param", reads={"bag": ["nope"]})(_takes_bag),
            r"reads names 'nope', which is not a parameter",
        ),
        (
            lambda: step("tests:computed", reads={"bag": [lambda p: [["a"]]]})(_takes_bag),
            r"reads names fields by parameter names, template lists or ALL_FIELDS, not <function",
        ),
    ],
)
def test_a_declaration_is_checked(declare_it, message):
    with pytest.raises(TypeError, match=message):
        _ = declare_it().inputs


def test_a_check_is_given_only_the_fields_read():
    @step(
        "tests:sum_a",
        reads={"bag": [["a"]]},
        writes={"bag": [["s"]]},
        check=lambda params, inputs: expect(inputs, "bag", "annchain:numpy"),
    )
    def sum_a(bag: Bag):
        bag["s",] = 1

    bag = Bag({("a",): np.ones(2), ("m",): sp.csr_matrix(np.ones((2, 2)))})
    sum_a(bag)
    assert bag["s",] == 1


def test_a_check_that_raises_refuses_the_plan_naming_the_step(stored):
    def unsure(params, inputs):
        raise RuntimeError("cannot say what it makes")

    @step("tests:unsure", reads={"bag": [["a"]]}, check=unsure)
    def unsure_step(bag: Bag):
        raise AssertionError("not run")

    in_memory = Plan({"bag": Bag({("a",): np.ones(1)})}, [{"step": unsure_step, "inputs": {"bag": "bag"}}])
    loaded = Plan(
        {"raw": InputPaths(stored)},
        [
            {"step": load, "inputs": {"source": "raw"}},
            {"step": double, "inputs": {"bag": "bag"}, "src": ["a"], "out": ["b"]},
            {"step": unsure_step, "inputs": {"bag": "bag"}},
        ],
    )
    for plan, i in ((in_memory, 1), (loaded, 3)):
        with pytest.raises(PlanError, match=rf"step {i} \(tests:unsure\): cannot say what it makes"):
            plan.run()


def test_a_name_is_registered_once_even_by_the_same_definition():
    def declare():
        @step("tests:again")
        def again(bag: Bag): ...

        return again

    def form():
        register_form("tests:again", lambda value: True)

    class Again: ...

    for register in (declare, form, lambda: register_type(Again, name="tests:a")):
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
    @step("tests:anything", outputs={"same": object})
    def anything(x: Any):
        return x

    assert anything(3) == 3
