from typing import Any

import numpy as np
import pytest
from toy import Bag, BagPaths, double, load

import annchain_core
from annchain_core import InputPaths, register_type, step
from annchain_core.fields import SameFieldsAs


class SubBag(Bag):
    """Of the registered type of Bag."""


def test_a_step_is_found_by_name():
    assert annchain_core.get_step("tests:double") is double and "tests:double" in annchain_core.installed_steps()
    assert double.bind({"src": ["a"], "out": ["b"]})["step"] == "tests:double"


def test_a_description_has_the_keys_its_type_declares():
    bound = load.bind()
    assert bound.keys() == annchain_core.BoundStepJSON.__annotations__.keys()
    for output in bound["outputs"].values():
        assert output.keys() == annchain_core.BoundOutputJSON.__annotations__.keys()


def test_registered_steps_are_not_callable():
    assert not callable(double)


def run_bag(s, bag, **params):
    return annchain_core.Plan(
        {"bag": bag},
        [{"step": s, "inputs": {"bag": "bag"}, **params}],
        returns={"bag": None, **dict.fromkeys(s.outputs)},
    ).run()


def test_whole_read_still_requires_explicit_fields(bag):
    @step("tests:mixed_reads", reads={"bag": ["use", "extra", ["required"]]})
    def mixed(bag: Bag, *, use: tuple, extra: list[tuple] | None = None):
        assert set(bag) == {("a",), ("m", "x"), ("required",)}

    with pytest.raises(annchain_core.PlanError, match="reads .*missing.*required"):
        run_bag(mixed, Bag(), use=["missing"])
    bag["required",] = np.ones(3)
    assert mixed.bind({"use": ["a"]})["reads"] == {"bag": None}
    run_bag(mixed, bag, use=["a"])


def test_an_edited_selection_can_be_a_new_output(bag):
    @step("tests:rename_field", reads={"bag": [["a"]]}, outputs={"renamed": (Bag, [["b"]])})
    def rename(bag: Bag):
        bag["b",] = bag.pop(("a",))
        return bag

    result = run_bag(rename, bag)
    assert set(result["renamed"]) == {("b",)}
    assert set(result["bag"]) == set(bag) == {("a",), ("m", "x")}
    assert np.shares_memory(result["renamed"]["b",], bag["a",])


def test_outputs_can_share_elements_but_need_separate_containers(bag):
    @step("tests:separate_outputs", reads={"bag": [["a"]]}, outputs={"first": Bag, "second": SameFieldsAs("bag")})
    def pair(bag: Bag, *, separate: bool):
        return {"first": bag, "second": Bag(bag) if separate else bag}

    with pytest.raises(ValueError, match="outputs 'first' and 'second' use the same container"):
        run_bag(pair, bag, separate=False)
    result = run_bag(pair, bag, separate=True)
    assert result["first"] is not result["second"]
    assert result["first"]["a",] is result["second"]["a",]


def test_opaque_outputs_can_be_the_same_value(bag):
    @step("tests:two_zeros", outputs={"x": int, "y": int})
    def zeros(bag: Bag):
        return {"x": 0, "y": 0}

    result = run_bag(zeros, bag)
    assert result["x"] == result["y"] == 0


def test_same_fields_as_uses_the_reads_before_the_step(bag):
    @step("tests:clear_selection", reads={"bag": [["a"]]}, outputs={"copy": SameFieldsAs("bag")})
    def clear(bag: Bag):
        bag.clear()
        return bag

    with pytest.raises(ValueError, match=r"lacks .*a"):
        run_bag(clear, bag)
    assert ("a",) in bag


@pytest.mark.parametrize("cls", [Bag, SubBag])
def test_writes_are_local_to_the_run(bag, cls):
    original = cls(bag)
    result = run_bag(double, original, src=["a"], out=["b"])
    np.testing.assert_array_equal(result["bag"]["b",], [0, 2, 4])
    assert ("b",) not in original


def test_a_step_that_writes_and_makes_outputs_returns_both(bag):
    @step("tests:fit_and_keep", reads={"bag": [["a"]]}, writes={"bag": [["fit"]]}, outputs={"model": int})
    def fit_and_keep(bag: Bag):
        return {("fit",): bag["a",] + 1}, 7

    result = run_bag(fit_and_keep, bag)
    assert result["model"] == 7
    np.testing.assert_array_equal(result["bag"]["fit",], [1, 2, 3])


def test_an_optional_write_keeps_the_same_return_shape(bag):
    @step("tests:maybe_fit", writes={"bag": ["out"]}, outputs={"model": int})
    def maybe_fit(bag: Bag, *, out: tuple | None = None):
        return ({} if out is None else {"out": np.ones(1)}), 7

    result = run_bag(maybe_fit, bag)
    assert result["model"] == 7 and result["bag"].keys() == bag.keys()
    assert ("fit",) in run_bag(maybe_fit, bag, out=["fit"])["bag"]


def test_list_writes_are_returned_by_path(bag):
    @step("tests:write_many", writes={"bag": ["outs"]})
    def write_many(bag: Bag, *, outs: list[tuple]):
        return {path: np.ones(1) for path in outs}

    assert run_bag(write_many, bag, outs=[])["bag"].keys() == bag.keys()
    assert ("b",) in run_bag(write_many, bag, outs=[["b"]])["bag"]


@step("tests:bad_write", writes={"bag": ["out", "outs"]})
def bad_write(bag: Bag, *, keys, outs: list[tuple], out: tuple | None = None):
    return {tuple(k) if isinstance(k, list) else k: np.ones(1) for k in keys}


@pytest.mark.parametrize(
    ("params", "keys", "message"),
    [
        ({}, ["out"], "out is None"),
        ({"outs": [["b"]]}, ["outs"], "outs is a list parameter"),
        ({"out": ["b"]}, ["out", ["b"]], "twice"),
        ({"out": ["b"]}, ["bad"], "bad_write.*invalid returned field"),
    ],
)
def test_returned_fields_must_name_one_path_once(bag, params, keys, message):
    with pytest.raises(ValueError, match=message):
        run_bag(bad_write, bag, keys=keys, **({"outs": []} | params))


def _unannotated(bag): ...


def _union(bag: Bag | int): ...


def _later(bag: "NotImportedYet"): ...  # type: ignore[name-defined]  # noqa: F821


def test_a_parameter_typed_as_fields_is_parsed_without_being_read(bag):
    seen = []

    @step("tests:typed_fields", reads={"bag": ["src"]})
    def typed(bag: Bag, *, src: tuple, also: list[tuple], one: tuple | None = None, keys: tuple[str, ...] = ()):
        seen.append((also, one, keys))

    run_bag(typed, bag, src=["a"], also=[["m", "x"]], one=["a"], keys=["k"])
    assert seen == [((("m", "x"),), ["a"], ["k"])]  # a field not read stays as given
    assert typed.bind({"src": ["a"], "also": [["m", "x"]]})["reads"] == {"bag": [["a"]]}
    with pytest.raises(TypeError, match=r"also is a list of fields, got 'a'"):
        typed.bind({"src": ["a"], "also": "a"})

    @step("tests:two_types")
    def two(bag: Bag, files: BagPaths, *, also: list[tuple]): ...

    with pytest.raises(TypeError, match=r"also is typed as fields, of inputs of two types; list it in reads or writes"):
        two.bind({"also": [["a"]]})


@pytest.mark.parametrize(
    "register",
    [
        lambda: step("double"),
        lambda: register_type(SubBag, name="subbag"),
    ],
    ids=["step", "type"],
)
def test_names_are_namespaced(register):
    with pytest.raises(ValueError, match="namespaced"):
        register()


def test_the_step_gets_only_its_reads_read_only(bag):
    @step("tests:peek", reads={"bag": ["src"]})
    def peek(bag: Bag, *, src):
        assert set(bag) == {src}
        with pytest.raises(ValueError, match="read-only"):
            bag[src][0] = 9

    run_bag(peek, bag, src=["a"])
    assert bag["a",].flags.writeable


def test_a_prefix_reads_every_field_under_it(bag):
    bag["m", "y"] = np.zeros(3)

    seen = []

    @step("tests:prefix", reads={"bag": [["m"]]})
    def prefix(bag: Bag):
        seen.append(set(bag))

    run_bag(prefix, bag)
    assert seen == [{("m", "x"), ("m", "y")}]


WRITES_OUT = {"reads": {"bag": [["a"]]}, "writes": {"bag": [["out"]]}}


@pytest.mark.parametrize(
    ("case", "declared", "body", "error", "message"),
    [
        ("other_field", WRITES_OUT, lambda bag: {("c",): 0}, ValueError, r"returned \['\[c\]'\] for 'bag'"),
        ("missing_field", WRITES_OUT, lambda bag: {}, ValueError, r"did not return \['\[out\]'\]"),
        ("local_edit", WRITES_OUT, lambda bag: bag.update({("out",): 1}) or {}, ValueError, "did not return .*out"),
        ("no_dict", WRITES_OUT, lambda bag: None, TypeError, "returns them as a dict, got NoneType"),
        ("undeclared", {}, lambda bag: 3, ValueError, "it declares no new outputs"),
        ("missing_output", {"outputs": {"x": int, "y": int}}, lambda bag: {"x": 1}, ValueError, "returned the outputs"),
        ("wrong_type", {"outputs": {"n": int}}, lambda bag: "3", TypeError, "output 'n' is declared int, got str"),
        (
            "wrong_fields",
            {"outputs": {"out": (Bag, [["k"]])}},
            lambda bag: Bag({("j",): np.ones(1)}),
            ValueError,
            r"has \['\[j\]'\] undeclared, lacks \['\[k\]'\]",
        ),
        (
            "writes_only",
            {**WRITES_OUT, "outputs": {"model": int}},
            lambda bag: {("out",): bag["a",]},
            TypeError,
            r"it returns \(writes, outputs\)",
        ),
    ],
)
def test_invalid_step_returns(bag, case, declared, body, error, message):
    @step(f"tests:invalid_{case}", **declared)
    def invalid(bag: Bag):
        return body(bag)

    with pytest.raises(error, match=message):
        run_bag(invalid, bag)


def test_declaration_resolves_parameters_and_templates():
    @step("tests:templates", reads={"bag": [["a"]]}, writes={"bag": ["out", ["{out[0]}", "info"]]})
    def templates(bag: Bag, *, out): ...

    shown = templates.bind({"out": ["pca"]})
    assert (shown["reads"], shown["writes"]) == ({"bag": [["a"]]}, {"bag": [["pca"], ["pca", "info"]]})
    with pytest.raises(TypeError, match="needs the parameters"):
        templates.bind()
    with pytest.raises(TypeError, match="takes no parameter"):
        templates.bind({"out": ["x"], "typo": 1})


def test_validate_params_runs_before_fields_are_formatted_with_the_parameters():
    def nonempty(keys):
        if len(keys) == 0:
            raise ValueError("keys is empty")

    @step("tests:formatted", reads={"bag": [["{keys[0]}"]]}, validate_params=nonempty)
    def formatted(bag: Bag, *, keys: tuple[str, ...]): ...

    with pytest.raises(ValueError, match="keys is empty"):
        formatted.bind({"keys": ()})


def test_validate_params_takes_the_parameters_it_names_as_the_step_does():
    seen = []

    @step("tests:validated", reads={"bag": ["src"]}, validate_params=lambda src, k: seen.append((src, k)))
    def validated(bag: Bag, *, src, k: int = 1, label: str = ""): ...

    @step("tests:validated_all", validate_params=lambda **params: seen.append(sorted(params)))
    def validated_all(bag: Bag, *, k: int = 1): ...

    validated.bind({"src": ["a"]})
    validated_all.bind()
    assert seen == [(("a",), 1), ["k"]]
    with pytest.raises(TypeError, match=r"validate_params takes \['nope'\], which are not parameters of the step"):
        step("tests:validated_wrong", validate_params=lambda nope: None)(lambda bag, *, k=1: None)


def test_none_for_a_list_of_fields_is_every_field_and_drop_leaves_some_out():
    @step("tests:take", reads={"bag": ["keep"]}, outputs={"taken": SameFieldsAs("bag", drop="drop")})
    def take(bag: Bag, *, keep: list[tuple] | None = None, drop: list[tuple] = []):  # noqa: B006
        return Bag({f: v for f, v in bag.items() if not any(f[: len(d)] == d for d in drop)})

    bag = Bag({("a",): np.ones(1), ("m", "x"): np.ones(1), ("m", "y"): np.ones(1)})
    assert take.bind()["reads"] == {"bag": None}
    assert set(run_bag(take, bag)["taken"]) == set(bag)
    assert set(run_bag(take, bag, drop=[["m", "x"]])["taken"]) == {("a",), ("m", "y")}
    assert set(run_bag(take, bag, keep=[["m"]], drop=[["m", "y"]])["taken"]) == {("m", "x")}
    assert take.bind({"drop": [["m"]]})["outputs"]["taken"]["fields"] == {"same_fields_as": "bag", "drop": [["m"]]}

    def drops_wrong(bag: Bag, *, k: int = 1): ...

    with pytest.raises(TypeError, match="drops 'k', which is not a list field parameter"):
        _ = step("tests:drops_wrong", outputs={"o": SameFieldsAs("bag", drop="k")})(drops_wrong).inputs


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
        return value.keys()

    def select(self, value, fields):
        return Sealed({k: v for k, v in value.items() if fields is None or k in fields})


register_type(Sealed, name="tests:sealed", handler=SealedFieldHandler())


def test_read_only_handlers_must_also_isolate_whole_inputs(monkeypatch):
    @step("tests:edit_sealed", reads_all=("sealed",))
    def edit(sealed: Sealed):
        sealed.clear()

    original = Sealed({("a",): 1})
    plan = annchain_core.Plan({"s": original}, [{"step": edit, "inputs": {"sealed": "s"}}], returns={"s": None})
    result = plan.run()["s"]
    assert result is not original and result == original == {("a",): 1}
    monkeypatch.setattr(SealedFieldHandler, "select", lambda self, value, fields: value)
    with pytest.raises(ValueError, match="private container"):
        plan.run()
    assert original == {("a",): 1}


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
        (
            lambda: step("tests:plain_copy", outputs={"bag": (Bag, SameFieldsAs("source"))})(_takes_plain_paths),
            r"'bag' is SameFieldsAs\('source'\), but InputPaths has no fields; give the class alone",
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
            lambda: step("tests:copy_of_no_input", outputs={"o": SameFieldsAs("bg")})(_takes_bag),
            r"output 'o' is SameFieldsAs\('bg'\), which is not an input",
        ),
        (
            lambda: annchain_core.get_step(_takes_bag),  # type: ignore[arg-type]
            r"is not declared with @annchain_core\.step",
        ),
        (
            lambda: step("tests:reads_no_param", reads={"bag": ["nope"]})(_takes_bag),
            r"reads names 'nope', which is not a parameter",
        ),
        (
            lambda: step("tests:computed", reads={"bag": [lambda p: [["a"]]]})(_takes_bag),
            r"reads names fields by parameter names or template lists, not <function",
        ),
    ],
)
def test_a_declaration_is_checked(declare_it, message):
    with pytest.raises(TypeError, match=message):
        _ = declare_it().inputs


def test_a_name_is_registered_once_even_by_the_same_definition():
    def declare():
        @step("tests:again")
        def again(bag: Bag): ...

        return again

    class Again: ...

    for register in (declare, lambda: register_type(Again, name="tests:a")):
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

    assert annchain_core.Plan({"x": 3}, [{"step": anything, "inputs": {"x": "x"}}], returns={"same": None}).run() == {
        "same": 3
    }
