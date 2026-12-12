# Forms and checks

A step declares the fields it reads and adds; its body is the code that runs. How a field is held is its **form**: a
SciPy CSR matrix in memory, a dask array of CSR blocks, a sparse dataset left on disk. A step that cares gives
`check=`, a function that refuses the forms it cannot take and says the forms of what it writes. The planner calls it
with what it knows of each field before anything runs, so a plan that would hand a step the wrong form is refused
before any data is read.

## One step, two forms

`example:add_filtered` sets counts below `min_count` to zero and adds the result as `layers["filtered"]`. It filters a
CSR matrix in memory, or each CSR block of a dask array with [`map_blocks`][map-blocks]:

```python
import anndata as ad
import dask.array as da
from scipy.sparse import csr_matrix

from annchain import step

X = ("layers", None)
FILTERED = ("layers", "filtered")
CSR = ("annchain:scipy-csr", "annchain:dask-scipy-csr")


def _csr_in_csr_out(params, inputs):
    """X as CSR, in memory or in dask blocks; the result is in X's form."""
    forms = inputs["adata"].get(X)
    if forms is None:  # not known before the step runs: checked again then
        return {}
    if not (csr := [f for f in forms if f in CSR]):
        raise ValueError(f"X is {', '.join(forms)}, expected one of {', '.join(CSR)}")
    return {"adata": {FILTERED: csr}}


def _filter(block, min_count):
    block = block.copy()  # the X a step is given is read-only
    block.data[block.data < min_count] = 0
    block.eliminate_zeros()
    return block


@step("example:add_filtered", reads={"adata": [X]}, writes={"adata": [FILTERED]}, check=_csr_in_csr_out)
def add_filtered(adata: ad.AnnData, *, min_count: float = 2):
    """X with counts below ``min_count`` set to zero, as ``layers["filtered"]``."""
    x = adata.X
    if isinstance(x, da.Array):
        adata.layers["filtered"] = x.map_blocks(_filter, min_count, meta=csr_matrix((0, 0), dtype=x.dtype))
    else:
        adata.layers["filtered"] = _filter(x, min_count)
```

`meta` tells dask that each block of the result is a CSR matrix. On a dask array the step adds a dask graph; anndata
computes it when a write step writes the field.

`check(params, inputs)` gets the bound parameters and, per input, the forms of each field the step reads:
`{"adata": {("layers", None): ("annchain:dask-scipy-csr",)}}`. Forms are `None` where the planner does not know them.
It returns the forms of what the step writes, per input written and new output, `{"adata": {FILTERED: forms}}`, or
nothing: a field without forms is checked by its readers when they run. An opaque input or output is one field,
`ALL_FIELDS`. A form ID the check returns must be registered. A step without `check` takes and makes any form.

The planner calls the check once every input of the step is bound, and the engine calls it again on the values when
the step runs, so what the planner could not see is checked then. After the step runs, the engine checks that what it
wrote has the forms its check gave.

## Loads decide the form, the planner checks it

A load is a step that reads paths and makes a new object. The paths’ type tells the planner, from metadata alone,
which fields the files hold and how each is stored; a load’s check is given those elements (files have no forms) and
says the forms it reads them in, from its parameters. The planner passes each field’s forms on to the checks of later
steps, before any data is read.

`anndata:load` reads each field into memory unless its `lazy` list names it (a dask array) or its `backed` list does
(left on disk); which fields can be read which way is in the
[annchain-anndata](https://github.com/theislab/annchain-anndata#bases-and-stores) README. This plan loads X lazily, as
a dask array of CSR blocks:

```yaml
inputs: {cells: cells.zarr}
steps:
  - {step: "anndata:load", inputs: {source: cells}, fields: [[layers, null]], lazy: [[layers, null]]}
  - {step: "example:add_filtered", inputs: {adata: adata}}
  - {step: "anndata:write", inputs: {adata: adata}, target: filtered.zarr, fields: [[layers, filtered]]}
```

With `backed: [[layers, null]]` instead, the plan is refused before anything is read:

```text
step 2 (example:add_filtered): X is anndata:csr-dataset, expected one of annchain:scipy-csr, annchain:dask-scipy-csr
```

`example:add_filtered` is defined in a Python module, so this plan runs from Python once the module is imported
(`Plan.load("chain.yml").run()`). For `annchain chain` to find it, its package registers it; see
[Your own step on the command line](#your-own-step-on-the-command-line).

A step whose check takes several forms for a field must handle each and give the same result. For readers that need a
lazy or backed field in memory, `anndata:add_materialized` reads it once into a new field, in the form it is given;
each such reader then uses that field:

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

A class registered without fields, or not registered at all, is opaque: a step gets the value whole, and its forms are
those of the field `ALL_FIELDS`. A path reaches a step as an `InputPaths` and the step opens it, so how it is opened is
a checked parameter. Data leaves through a step with an `OutputPath` parameter:

```python
import json

import zarr

from annchain import InputPaths, OutputPath, step
from annchain.fields import ALL_FIELDS

ZARR = "annchain:zarr-array"


@step("example:open_array", outputs={"array": zarr.Array}, check=lambda params, inputs: {"array": {ALL_FIELDS: ZARR}})
def open_array(source: InputPaths, *, path: str):
    """The array at ``path`` in the zarr file ``source``, read-only."""
    return zarr.open_array(source.path, mode="r", path=path)


def _zarr_array(params, inputs):
    if (forms := inputs["array"][ALL_FIELDS]) is not None and ZARR not in forms:
        raise ValueError(f"array is {', '.join(forms)}, expected {ZARR}")


@step("example:total", outputs={"total": float}, check=_zarr_array)
def total(array: zarr.Array):
    """The sum of ``array``."""
    return float(array[...].sum())


@step("example:save_total")
def save_total(total: float, *, target: OutputPath):
    """``total`` as a JSON file."""
    with target.path.open("x") as f:  # "x": fails if the path exists
        json.dump(total, f)
```

```yaml
inputs: {store: counts.zarr}
steps:
  - {step: "example:open_array", inputs: {source: store}, outputs: {array: counts}, path: X/data}
  - {step: "example:total", inputs: {array: counts}}
  - {step: "example:save_total", inputs: {total: total}, target: total.json}
```

`example:open_array` says it makes a zarr array, so the planner runs the check of `example:total` on that form before
anything is opened. The write step writes `total.json`; the plan refuses to run if it exists.

## Your own step on the command line

A step in a package of your own, `mysteps`, with a **field parameter**: `out` names the obs column the step adds.
`writes={"adata": ["out"]}` declares that the step adds the field `out` names, so a plan can choose it. The planner
parses `out` as a field (in Python, the tuple `("obs", "n_detected")`) and passes it to `validate_params` and to the
step:

```python
# src/mysteps/__init__.py
import anndata as ad
import numpy as np

from annchain import step
from annchain.fields import Field

X = ("layers", None)


def _check(params):
    if params["out"][0] != "obs" or len(params["out"]) != 2:
        raise ValueError(f"out is an obs column, got {list(params['out'])}")


@step("mysteps:add_detected", reads={"adata": [X]}, writes={"adata": ["out"]}, validate_params=_check)
def add_detected(adata: ad.AnnData, *, out: Field, min_count: float = 1):
    """The number of genes with at least ``min_count`` counts in X, per cell, as the obs column ``out``."""
    adata.obs[out[1]] = np.asarray((adata.X >= min_count).sum(axis=1)).ravel()
```

Without `check`, the step takes X in any form, and the planner knows no form for the new column; each reader checks
the form it gets when it runs.

From Python, the step is a function:

```python
from annchain import InputPaths
from annchain_anndata import load
from mysteps import add_detected

adata = load(InputPaths("data/cells.zarr"), fields=[["layers", None]])
add_detected(adata, out=["obs", "n_detected"], min_count=2)
```

The command line, and any process that reads a plan file, finds a step through the `annchain.steps` entry points of
the installed packages. Each entry point’s value is a module that registers steps; its name is free:

```toml
# pyproject.toml
[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[project]
name = "mysteps"
version = "0.1.0"
dependencies = ["annchain", "annchain-anndata"]

[project.entry-points."annchain.steps"]
mysteps = "mysteps"
```

A plan naming a step not registered yet, and `annchain list`, import every module of the group. Once the package is
installed (`pip install -e .`), the step runs from a plan file:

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
