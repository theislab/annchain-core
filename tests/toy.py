"""A toy type made of fields, and steps on it: the core is tested without any real data library."""

import json

import numpy as np

from annchain import InputPaths, OutputPath, register_type, step
from annchain.fields import ALL_FIELDS, CollectionHandler, Field, same_fields_as
from annchain.fields.utils import field_is_under_any, format_field


class Bag(dict):
    """Fields are the keys, tuples of names; the values arrays."""


class BagFieldHandler:
    def parse(self, f):
        if not isinstance(f, list | tuple) or not all(isinstance(k, str) for k in f):
            raise ValueError(f"a bag field is a list of names, got {f!r}")
        return tuple(f)

    def fields(self, value):
        return dict(value)

    def select(self, value, fields):
        out = Bag()
        for k, x in value.items():
            if field_is_under_any(k, fields):
                x = x.view()
                x.flags.writeable = False
                out[k] = x
        return out

    def put(self, value, field, element):
        value[field] = element


register_type(Bag, name="tests:bag", handler=BagFieldHandler())
register_type(list[Bag], name="tests:bags", handler=CollectionHandler(list, Bag))
register_type(dict[str, Bag], name="tests:bag-dict", handler=CollectionHandler(dict, Bag))


def expect(inputs, name, cls):
    """Refuse an input ``name`` whose known elements read are not of class ``cls``: a step's own form check."""
    for f, element in inputs[name].items():
        if element is not None and not isinstance(element, cls):
            raise TypeError(
                f"{name}{format_field(f) if f else ''} is {type(element).__name__}, expected {cls.__name__}"
            )


@step(
    "tests:double",
    reads={"bag": ["src"]},
    writes={"bag": ["out"]},
    check=lambda params, inputs: expect(inputs, "bag", np.ndarray),
)
def double(bag: Bag, *, src, out):
    """``src`` times two, into ``out``."""
    bag[out] = bag[src] * 2


class BagPaths(InputPaths):
    """JSON files read as one bag."""


class BagPathsFieldHandler:
    """A bag file's fields, its keys; listing them reads the file, as the toy has no metadata."""

    parse = BagFieldHandler.parse

    def fields(self, paths):
        return {tuple(k.split("/")): v for p in paths.paths for k, v in json.loads(p.read_text()).items()}

    def select(self, paths, fields):
        return paths


register_type(BagPaths, name="tests:bag-paths", handler=BagPathsFieldHandler())


@step(
    "tests:load",
    reads={"source": ["fields"]},
    outputs={"bag": (Bag, same_fields_as("source"))},
)
def load(source: BagPaths, *, fields: list[Field] = [ALL_FIELDS]):  # noqa: B006
    """A bag from JSON files, ``fields`` of them."""
    d = BagPathsFieldHandler().fields(source)
    return Bag({k: np.asarray(v) for k, v in d.items() if field_is_under_any(k, fields)})


@step("tests:save", reads={"bag": ["fields"]})
def save(bag: Bag, *, target: OutputPath, fields: list[Field] = [ALL_FIELDS]):  # noqa: B006
    """``fields`` of ``bag`` as a JSON file."""
    with target.path.open("x") as f:  # "x": fails if the path exists
        json.dump({"/".join(k): v.tolist() for k, v in bag.items()}, f)
