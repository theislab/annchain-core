"""A toy type made of fields, and steps on it: the core is tested without any real data library."""

import json

import numpy as np

from annchain import InputPaths, OutputPath, register_type, step
from annchain.fields import Field, SameFieldsAs
from annchain.fields.utils import field_is_under_any


class Bag(dict):
    """Fields are the keys, tuples of names; the values arrays."""


class Key:
    """A reference to one bag field, such as anndata.acc's A.obsm["pca"] for an AnnData."""

    def __init__(self, *names):
        self.names = names


class BagFieldHandler:
    def parse(self, f):
        if isinstance(f, Key):
            f = f.names
        if not isinstance(f, list | tuple) or not all(isinstance(k, str) for k in f):
            raise ValueError(f"a bag field is a list of names, got {f!r}")
        return tuple(f)

    def fields(self, value):
        return dict(value)

    def select(self, value, fields):
        out = Bag()
        for k, x in value.items():
            if fields is None or field_is_under_any(k, fields):
                x = x.view()
                x.flags.writeable = False
                out[k] = x
        return out

    def put(self, value, field, element):
        value[field] = element


register_type(Bag, name="tests:bag", handler=BagFieldHandler())


@step(
    "tests:double",
    reads={"bag": ["src"]},
    writes={"bag": ["out"]},
)
def double(bag: Bag, *, src, out):
    """``src`` times two, into ``out``."""
    bag[out] = bag[src] * 2


class BagPaths(InputPaths):
    """JSON files read as one bag."""


class BagPathsFieldHandler:
    """A bag file's fields, its keys; listing them reads the file, as the toy has no metadata."""

    def parse(self, f):
        return BagFieldHandler().parse(f)

    def fields(self, paths):
        return {tuple(k.split("/")): v for p in paths.paths for k, v in json.loads(p.read_text()).items()}

    def select(self, paths, fields):
        return paths


register_type(BagPaths, name="tests:bag-paths", handler=BagPathsFieldHandler())


@step(
    "tests:load",
    reads={"source": ["fields"]},
    outputs={"bag": (Bag, SameFieldsAs("source"))},
)
def load(source: BagPaths, *, fields: list[Field] | None = None):
    """A bag from JSON files, ``fields`` of them (``None``: every field)."""
    d = BagPathsFieldHandler().fields(source)
    return Bag({k: np.asarray(v) for k, v in d.items() if fields is None or field_is_under_any(k, fields)})


@step("tests:save", reads={"bag": ["fields"]})
def save(bag: Bag, *, target: OutputPath, fields: list[Field] | None = None):
    """``fields`` of ``bag`` as a JSON file."""
    with target.path.open("x") as f:  # "x": fails if the path exists
        json.dump({"/".join(k): v.tolist() for k, v in bag.items()}, f)
