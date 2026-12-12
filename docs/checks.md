# Checks

A step declares the fields it reads and adds; its body is the code that runs. How a field’s element is held (a SciPy
CSR matrix in memory, a dask array of CSR blocks, a sparse dataset left on disk) is not part of its type, and annchain
does not track it. A step that takes only some of these gives `check=`, a function that refuses the elements it cannot
take. The planner calls it before anything runs with the elements it has, and the engine calls it again on the values
just before the step runs.

## One step, two kinds of X

`example:add_filtered` sets counts below `min_count` to zero and adds the result as `layers["filtered"]`. It filters a
CSR matrix in memory, or each CSR block of a dask array with [`map_blocks`][map-blocks], and refuses anything else:

```python
import anndata as ad
import dask.array as da
from scipy.sparse import csr_matrix

from annchain import step

X = ("layers", None)
FILTERED = ("layers", "filtered")


def _is_csr(x):
    return isinstance(x, csr_matrix) or (isinstance(x, da.Array) and isinstance(x._meta, csr_matrix))


def _csr_only(params, inputs):
    """X as CSR, in memory or in dask blocks."""
    x = inputs["adata"].get(X)
    if x is not None and not _is_csr(x):  # None: not known before the step runs, checked again then
        raise TypeError(f"X is a {type(x).__name__}; add_filtered takes CSR, in memory or in dask blocks")


def _filter(block, min_count):
    block = block.copy()  # the X a step is given is read-only
    block.data[block.data < min_count] = 0
    block.eliminate_zeros()
    return block


@step("example:add_filtered", reads={"adata": [X]}, writes={"adata": [FILTERED]}, check=_csr_only)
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

`check(params, inputs)` gets the bound parameters and, per input, the element of each field the step reads:
`{"adata": {("layers", None): <the X>}}`. An opaque input is one field, `ALL_FIELDS`. It raises to refuse them; what
it returns is ignored. A check must not load data: it looks at what a value is, not at what it holds. A step without
a check takes its inputs as they are.

## What the planner sees

The planner has the elements of in-memory inputs, and of files what their type’s handler lists from metadata, such as
how each field is stored. A field an earlier step makes, a load’s output included, is `None`: the planner tracks which
fields exist, not how they are held. So `add_filtered` on an in-memory AnnData whose X is dense is refused before
anything runs; after a load, its check runs when the step is about to run, before it computes anything:

```yaml
inputs: {cells: cells.zarr}
steps:
  - {step: "anndata:load", inputs: {source: cells}, fields: [[layers, null]], lazy: [[layers, null]]}
  - {step: "example:add_filtered", inputs: {adata: adata}}
  - {step: "anndata:write", inputs: {adata: adata}, target: filtered.zarr, fields: [[layers, filtered]]}
```

With `backed: [[layers, null]]` instead of `lazy`, X stays on disk, and the plan stops at step 2 with the check’s
message. A load’s own check sees how the files hold each field, so a load can refuse, before anything runs, to read a
field in a way its storage does not allow.

`example:add_filtered` is defined in a Python module, so this plan runs from Python once the module is imported
(`Plan.load("chain.yml").run()`). For `annchain chain` to find it, its package registers it; see
[Your own step on the command line](#your-own-step-on-the-command-line).

A step that takes a field in several representations must handle each and give the same result. The engine itself
never converts a value; a step that converts says what it costs, and a plan can use one to read a lazy or backed field
into memory once for several readers.

## Whole values

A class registered without fields, or not registered at all, is opaque: a step gets the value whole. A path reaches a
step as an `InputPaths` and the step opens it, so how it is opened is a checked parameter. Data leaves through a step
with an `OutputPath` parameter:

```python
import json

import zarr

from annchain import InputPaths, OutputPath, step


@step("example:open_array", outputs={"array": zarr.Array})
def open_array(source: InputPaths, *, path: str):
    """The array at ``path`` in the zarr file ``source``, read-only."""
    return zarr.open_array(source.path, mode="r", path=path)


@step("example:total", outputs={"total": float})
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

The planner checks that `example:total` takes what `example:open_array` declares it makes, a `zarr.Array`, before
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

Without `check`, the step takes X as it is.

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
