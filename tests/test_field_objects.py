"""A type whose fields are objects: steps get the objects, the engine holds their tuple paths."""

from dataclasses import dataclass

import numpy as np
import pytest

from annchain_core import Plan, register_type, step


@dataclass(frozen=True)
class Key:
    """One field of a box: ``Key(("m", "x"))``."""

    names: tuple[str, ...]


@dataclass(frozen=True)
class Slot:
    """Every field under a name: ``Slot(("m",))``."""

    names: tuple[str, ...]


class Box(dict):
    """Fields are the keys, tuples of names; the values arrays."""


class BoxFieldHandler:
    field_types = (Key, Slot)

    def parse(self, field):
        if isinstance(field, Key | Slot):
            return field
        if not isinstance(field, list | tuple) or not all(isinstance(name, str) for name in field):
            raise ValueError(f"a box field is a list of names, got {field!r}")
        return Key(tuple(field)) if len(field) == 2 else Slot(tuple(field))

    def path(self, field):
        return field.names

    def fields(self, value):
        return value.keys()

    def get(self, value, field):
        return value[field]

    def select(self, value, fields):
        return Box(
            {
                key: array
                for key, array in value.items()
                if fields is None or any(key[: len(prefix)] == prefix for prefix in fields)
            }
        )

    def put(self, value, field, element):
        value[field] = element


register_type(Box, name="tests:box", handler=BoxFieldHandler())
GOT: dict = {}


@step("tests:box_copy", reads={"box": ["src"]}, writes={"box": ["out", ["meta", "{out[1]}"]]})
def box_copy(box: Box, *, src: Key, out: Key, also: list[Key | Slot] = [], n: int = 1):  # noqa: B006
    """``src`` into ``out``, and its length into ``[meta, <key of out>]``."""
    GOT.update(src=src, also=also)
    return {"out": box[src.names] * n, ("meta", out.names[1]): np.asarray(len(box[src.names]))}


def test_a_step_gets_field_objects_and_a_template_formats_their_paths():
    box = Box({("m", "x"): np.arange(3.0)})
    spec = {"step": box_copy, "inputs": {"box": "box"}, "src": ["m", "x"], "out": Key(("m", "y")), "also": [["m"]]}
    box = Plan({"box": box}, [spec], returns={"box": None}).run()["box"]
    assert GOT == {"src": Key(("m", "x")), "also": (Slot(("m",)),)}
    assert set(box) == {("m", "x"), ("m", "y"), ("meta", "y")}


def test_a_parameter_annotated_with_the_field_classes_is_a_field_parameter():
    assert set(box_copy.typed_as_fields) == {"src", "out", "also"}
    bound = box_copy.bind({"src": Key(("m", "x")), "out": ["m", "y"], "also": [Slot(("m",))]})
    assert bound["params"] == {"src": ["m", "x"], "out": ["m", "y"], "also": [["m"]], "n": 1}
    assert bound["writes"] == {"box": [["m", "y"], ["meta", "y"]]}


def test_a_plan_file_holds_field_objects_as_lists():
    copy = {"step": "tests:box_copy", "inputs": {"box": "box"}, "src": Key(("m", "x")), "out": Key(("m", "y"))}
    plan = Plan({"box": Box({("m", "x"): np.ones(2)})}, [copy], returns={"box": [["m", "y"]]})
    written = plan.steps[0].to_dict()
    assert {k: written[k] for k in ("src", "out", "also", "n")} == {
        "src": ["m", "x"],
        "out": ["m", "y"],
        "also": [],
        "n": 1,
    }
    assert set(plan.run()["box"]) == {("m", "y")}


def test_field_is_gone():
    with pytest.raises(ImportError):
        from annchain_core.fields import Field  # noqa: F401
