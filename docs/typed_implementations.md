# Typed implementations

A step is a contract: the fields it reads and adds. Its code is one or more implementations, each declaring the forms
it accepts and produces: a SciPy CSR matrix in memory, a dask array of CSR blocks, a sparse dataset left on disk. The
planner checks these forms against what each load gives before anything runs.

## One step, two implementations

`example:add_filtered` sets counts below `min_count` to zero and adds the result as `layers["filtered"]`. The `scipy`
implementation filters a CSR matrix in memory; the `dask` one applies the same filter to each CSR block with
[`map_blocks`][map-blocks]:

```python
import anndata as ad
from scipy.sparse import csr_matrix

from annchain import implementation, step

X = ("layers", None)
FILTERED = ("layers", "filtered")


@step("example:add_filtered", default="scipy", reads={"adata": [X]}, writes={"adata": [FILTERED]})
def add_filtered(adata: ad.AnnData, *, min_count: float = 2):
    """X with counts below ``min_count`` set to zero, as ``layers["filtered"]``."""


def _filter(block, min_count):
    block = block.copy()  # the X a step is given is read-only
    block.data[block.data < min_count] = 0
    block.eliminate_zeros()
    return block


@implementation(
    add_filtered,
    name="scipy",
    accepts={"adata": {X: "annchain:scipy-csr"}},
    produces={"adata": {FILTERED: "annchain:scipy-csr"}},
)
def _(adata, *, min_count):
    adata.layers["filtered"] = _filter(adata.X, min_count)


@implementation(
    add_filtered,
    name="dask",
    accepts={"adata": {X: "annchain:dask-scipy-csr"}},
    produces={"adata": {FILTERED: "annchain:dask-scipy-csr"}},
)
def _(adata, *, min_count):
    x = adata.X
    adata.layers["filtered"] = x.map_blocks(_filter, min_count, meta=csr_matrix((0, 0), dtype=x.dtype))
```

The step’s body is only its docstring; the code is in the implementations. An implementation takes the step’s
parameters, without their defaults. `meta` tells dask that each block of the result is a CSR matrix. The `dask`
implementation adds a dask graph; anndata computes it when a write step writes the field.

Which implementation runs is named, never guessed from the data: `impl:` in a plan, `impl=` in a direct call, else
the step’s `default`. A package adding an implementation therefore changes no plan, and a plan written to YAML names
the implementation each step ran.
Implementation names are per step; a package adding one to another package’s step prefixes it, as in `rapids:gpu`.

```python
from annchain import InputPaths
from annchain_extra import load

adata = load(InputPaths("cells.zarr"), fields=[X])
add_filtered(adata, impl="scipy")
lazy = load(InputPaths("cells.zarr"), fields=[X], lazy=[X])
add_filtered(lazy, impl="dask")
```

`accepts` and `produces` map each input (and new output) to forms, per field or for the whole value. A field key is a
field tuple such as `X`, or the name of a field parameter such as `"use"`. Forms are one ID or a tuple of them
(`("annchain:scipy-csr", "annchain:dask-scipy-csr")` accepts either); what is left out takes or makes any form, so `{}` checks nothing. Either may also be a callable that takes
the parameters and returns the whole mapping, as `anndata:add_materialized` does to produce the form its `form` parameter
names. A `produces` callable also gets the inputs’ forms, `{input: {field: forms}}`, so `anndata:select` says its
output holds its input’s fields read into memory.

## Loads decide the form, the planner checks it

A load is a step that reads paths and makes a new object. The paths’ type tells the planner, from metadata alone,
which fields the files hold and how each is stored; the load’s parameters decide the forms it reads them in. The planner compares
each field’s forms with what every later step accepts for it, before any data is read.

`anndata:load` reads each field into memory unless its `lazy` list names it (a dask array) or its
`backed` list does (left on disk); which fields can be read which way is in the
[annchain-extra](https://github.com/theislab/annchain-extra#bases-and-stores) README. This plan loads X lazily, as a dask
array of CSR blocks, and runs the `dask` implementation:

```yaml
inputs: {cells: cells.zarr}
steps:
  - {step: "anndata:load", inputs: {source: cells}, fields: [[layers, null]], lazy: [[layers, null]]}
  - {step: "example:add_filtered", inputs: {adata: adata}, impl: dask}
  - {step: "anndata:write", inputs: {adata: adata}, target: filtered.zarr, fields: [[layers, filtered]]}
```

With `impl: scipy` instead, the plan is refused before anything is read:

```text
step 2 (example:add_filtered/scipy): input 'adata': 'adata'[layers, null] is annchain:dask-scipy-csr, expected ('annchain:scipy-csr',)
```

With `backed: [[layers, null]]` both implementations are refused, since neither accepts `anndata:csr-dataset`. A
field without declared forms is passed in whatever form it has.

`example:add_filtered` is defined in a Python module, so this plan runs from Python once the module is imported
(`Plan.load("chain.yml").run()`). For `annchain chain` to find it, its package registers it; see
[Your own step on the command line](#your-own-step-on-the-command-line).

An implementation that declares several forms for a field must handle each and give the same result. For readers that
need a lazy or backed field in memory, `anndata:add_materialized` reads it once into a new field, in the form it is
given; each such reader then uses that field:

```yaml
inputs: {cells: cells.zarr}
steps:
  - {step: "anndata:load", inputs: {source: cells}, fields: [[layers, null]], lazy: [[layers, null]]}
  - {step: "anndata:add_pca", inputs: {adata: adata}, use: [layers, null], out: [obsm, pca], n_comps: 3}
  - {step: "anndata:add_materialized", inputs: {adata: adata}, use: [layers, null], out: [layers, counts], form: "annchain:scipy-csr"}
  - {step: "anndata:add_normalized", inputs: {adata: adata}, use: [layers, counts], out: [layers, lognorm]}
```

The engine itself never converts a value; a step that converts says what it costs.

## Whole values

A class registered without fields, or not registered at all, is opaque: a step gets the value whole, and forms apply to
the whole value. A path reaches a step as an `InputPaths` and the step opens it, so how it is opened is a checked
parameter. Data leaves through a step with an `OutputPath` parameter:

```python
import json

import zarr

from annchain import InputPaths, OutputPath, implementation, step


@step("example:open_array", default="zarr", outputs={"array": zarr.Array})
def open_array(source: InputPaths, *, path: str):
    """The array at ``path`` in the zarr file ``source``, read-only."""


@implementation(open_array, name="zarr", accepts={}, produces={"array": "annchain:zarr-array"})
def _(source, *, path):
    return zarr.open_array(source.path, mode="r", path=path)


@step("example:total", default="zarr", outputs={"total": float})
def total(array: zarr.Array):
    """The sum of ``array``."""


@implementation(total, name="zarr", accepts={"array": "annchain:zarr-array"}, produces={})
def _(array):
    return float(array[...].sum())


@step("example:save_total", default="json")
def save_total(total: float, *, target: OutputPath):
    """``total`` as a JSON file."""


@implementation(save_total, name="json", accepts={}, produces={})
def _(total, *, target):
    target.path.write_text(json.dumps(total))
```

```yaml
inputs: {store: counts.zarr}
steps:
  - {step: "example:open_array", inputs: {source: store}, outputs: {array: counts}, path: X/data}
  - {step: "example:total", inputs: {array: counts}}
  - {step: "example:save_total", inputs: {total: total}, target: total.json}
```

`example:open_array` declares that it produces a zarr array, so the planner checks that `example:total` accepts one
before anything is opened. The write step writes to a staged path; the plan publishes `total.json` once every step has
run, and refuses to run if it exists.

## Your own step on the command line

A step in a package of your own, `mysteps`, with a **field parameter**: `out` names the obs column the step adds.
`writes={"adata": ["out"]}` declares that the step adds the field `out` names, so a plan can choose it. The planner
parses `out` as a field (in Python, the tuple `("obs", "n_detected")`) and passes it to `validate_params` and to the
implementation:

```python
# src/mysteps/__init__.py
import anndata as ad
import numpy as np

from annchain import implementation, step
from annchain.fields import Field

X = ("layers", None)


def _check(params):
    if params["out"][0] != "obs" or len(params["out"]) != 2:
        raise ValueError(f"out is an obs column, got {list(params['out'])}")


@step("mysteps:add_detected", default="numpy", reads={"adata": [X]}, writes={"adata": ["out"]}, validate_params=_check)
def add_detected(adata: ad.AnnData, *, out: Field, min_count: float = 1):
    """The number of genes with at least ``min_count`` counts in X, per cell, as the obs column ``out``."""


@implementation(
    add_detected,
    name="numpy",
    accepts={"adata": {X: ("annchain:numpy", "annchain:scipy-csr")}},
    produces={},
)
def _(adata, *, out, min_count):
    adata.obs[out[1]] = np.asarray((adata.X >= min_count).sum(axis=1)).ravel()
```

`produces={}` declares no forms for what the step adds. The planner then cannot check the new column against later
readers; each reader checks the form it gets when it runs.

From Python, the step is a function:

```python
from annchain import InputPaths
from annchain_extra import load
from mysteps import add_detected

adata = load(InputPaths("data/cells.zarr"), fields=[["layers", None]])
add_detected(adata, out=["obs", "n_detected"], min_count=2)
```

The command line, and any process that reads a plan file, finds a step through the `annchain.steps` entry points of
the installed packages. Each entry point is named like the step, and its value is the module that registers it:

```toml
# pyproject.toml
[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[project]
name = "mysteps"
version = "0.1.0"
dependencies = ["annchain", "annchain-extra"]

[project.entry-points."annchain.steps"]
"mysteps:add_detected" = "mysteps"
```

A plan naming `mysteps:add_detected` imports `mysteps` through the entry point of that name. `annchain list`, and a
plan asking for an implementation not registered yet, import every module of the group, so a package that adds an
implementation to another package’s step lists its module there too. Once the package is installed (`pip install -e .`),
the step runs from a plan file:

```yaml
inputs: {cells: data/cells.zarr}
steps:
  - {step: "anndata:load", inputs: {source: cells}, fields: [[layers, null]]}
  - {step: "mysteps:add_detected", inputs: {adata: adata}, out: [obs, n_detected], min_count: 2}
  - {step: "anndata:write", inputs: {adata: adata}, target: prep/detected.zarr, fields: [[obs, n_detected]]}
```

```bash
annchain list
annchain bind mysteps:add_detected --set out='[obs, n_detected]'
annchain chain -f detected.yml
```

[map-blocks]: https://docs.dask.org/en/stable/generated/dask.array.Array.map_blocks.html
