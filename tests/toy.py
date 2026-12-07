"""A toy type made of fields, and steps on it: the core is tested without any real data library."""

import json

import numpy as np

from annchain import (
    InputPaths,
    OutputPath,
    implementation,
    register_type,
    step,
)
from annchain.fields import ALL_FIELDS, CollectionHandler, Field
from annchain.fields.utils import field_is_under_any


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


@step("tests:double", default="numpy", reads={"bag": ["src"]}, writes={"bag": ["out"]})
def double(bag: Bag, *, src, out):
    """``src`` times two, into ``out``."""


@implementation(
    double, name="numpy", accepts={"bag": {"src": "annchain:numpy"}}, produces={"bag": {"out": "annchain:numpy"}}
)
def _double(bag, *, src, out):
    bag[out] = bag[src] * 2


def _stored(source, *, fields):
    """A bag file's fields from its keys; each is read as numpy."""
    return {tuple(k.split("/")): ("annchain:numpy",) for p in source.paths for k in json.loads(p.read_text())}


@step("tests:load", default="json", outputs={"bag": (Bag, ["fields"])}, stored=_stored)
def load(source: InputPaths, *, fields: list[Field] = [ALL_FIELDS]):  # noqa: B006
    """A bag from JSON files, ``fields`` of them."""


@implementation(load, name="json", accepts={}, produces={})
def _load(source, *, fields):
    d = {tuple(k.split("/")): np.asarray(v) for p in source.paths for k, v in json.loads(p.read_text()).items()}
    return Bag({k: v for k, v in d.items() if field_is_under_any(k, fields)})


@step("tests:save", default="json", reads={"bag": ["fields"]})
def save(bag: Bag, *, target: OutputPath, fields: list[Field] = [ALL_FIELDS]):  # noqa: B006
    """``fields`` of ``bag`` as a JSON file."""


@implementation(save, name="json", accepts={}, produces={})
def _save(bag, *, target, fields):
    target.path.write_text(json.dumps({"/".join(k): v.tolist() for k, v in bag.items()}))
