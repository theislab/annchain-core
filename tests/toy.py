"""A toy type made of fields, and steps on it: the core is tested without any real data library."""

import contextlib
import io
import json

import numpy as np

from annchain import (
    InputPaths,
    OutputPath,
    implementation,
    register_type,
    step,
)
from annchain._cli import main
from annchain.fields import ALL_FIELDS, CollectionHandler, Field, same_fields_as
from annchain.fields.utils import field_is_under_any


def bound(step, **params) -> dict:
    """What ``annchain bind`` shows of ``step`` with ``params``: its parameters, reads and writes."""
    argv = ["bind", step if isinstance(step, str) else step.name]
    with contextlib.redirect_stdout(out := io.StringIO()):
        main(argv + [a for k, v in params.items() for a in ("--set", f"{k}={json.dumps(v)}")])
    return json.loads(out.getvalue())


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
    default="json",
    reads={"source": ["fields"]},
    outputs={"bag": (Bag, same_fields_as("source"))},
)
def load(source: BagPaths, *, fields: list[Field] = [ALL_FIELDS]):  # noqa: B006
    """A bag from JSON files, ``fields`` of them."""


@implementation(load, name="json", accepts={}, produces={"bag": {ALL_FIELDS: "annchain:numpy"}})
def _load(source, *, fields):
    d = BagPathsFieldHandler().fields(source)
    return Bag({k: np.asarray(v) for k, v in d.items() if field_is_under_any(k, fields)})


@step("tests:save", default="json", reads={"bag": ["fields"]})
def save(bag: Bag, *, target: OutputPath, fields: list[Field] = [ALL_FIELDS]):  # noqa: B006
    """``fields`` of ``bag`` as a JSON file."""


@implementation(save, name="json", accepts={}, produces={})
def _save(bag, *, target, fields):
    target.path.write_text(json.dumps({"/".join(k): v.tolist() for k, v in bag.items()}))
