# Checks

A step declares the fields it reads and adds; its body is the code that runs. How a field’s element is held (a SciPy
CSR matrix in memory, a dask array of CSR blocks, a sparse dataset left on disk) is not part of its type, and annchain
does not track it. A step that takes only some of these checks what it is given at the start of its body and raises
before it computes anything.

## One step, two kinds of X

`example:add_filtered` sets counts below `min_count` to zero and adds the result as `layers["filtered"]`. It filters a
CSR matrix in memory, or each CSR block of a dask array with [`map_blocks`][map-blocks], and refuses anything else:

```python
import anndata as ad
import dask.array as da
from scipy.sparse import csr_matrix

from annchain_core import step


def _filter(block, min_count):
    block = block.copy()  # other tasks may share this block
    block.data[block.data < min_count] = 0
    block.eliminate_zeros()
    return block


@step("example:add_filtered", reads={"adata": [["layers", None]]}, writes={"adata": [["layers", "filtered"]]})
def add_filtered(adata: ad.AnnData, *, min_count: float = 2):
    """X with counts below ``min_count`` set to zero, as ``layers["filtered"]``."""
    x = adata.X
    if isinstance(x, da.Array) and isinstance(x._meta, csr_matrix):
        return {("layers", "filtered"): x.map_blocks(_filter, min_count, meta=csr_matrix((0, 0), dtype=x.dtype))}
    elif isinstance(x, csr_matrix):
        return {("layers", "filtered"): _filter(x, min_count)}
    else:
        raise TypeError(f"X is a {type(x).__name__}; add_filtered takes CSR, in memory or in dask blocks")
```

`meta` tells dask that each block of the result is a CSR matrix. On a dask array the step adds a dask graph; anndata
computes it when a write step writes the field.

## What the planner sees

The planner tracks which fields exist, not how they are held. A plan that runs `add_filtered` on a dense X passes the
plan check and stops when `add_filtered` runs, before it computes anything; the steps before it have run:

```yaml
inputs: {cells: cells.zarr}
steps:
  - {step: "anndata:load", inputs: {source: cells}, fields: [[layers, null]], lazy: [[layers, null]]}
  - {step: "example:add_filtered", inputs: {adata: adata}}
  - {step: "anndata:write", inputs: {adata: adata}, target: filtered.zarr, fields: [[layers, filtered]]}
```

With `backed: [[layers, null]]` instead of `lazy`, X stays on disk, and the plan stops at step 2 with the step’s
message.

`example:add_filtered` is defined in a Python module, so this plan runs from Python once the module is imported
(`Plan.load("chain.yml").run()`). For `annchain chain` to find it, its package registers it; see
[Your own step on the command line](#your-own-step-on-the-command-line).

A step that takes a field in several representations must handle each and give the same result. The engine itself
never converts a value; a step that converts says which representations it takes, and a plan can use one to read a
lazy or backed field into memory once for several readers.

## Whole values

A class registered without fields, or not registered at all, is opaque: a step gets the value whole. A path reaches a
step as an `InputPaths` and the step opens it, so how it is opened is a checked parameter. Data leaves through a step
with an `OutputPath` parameter:

```python
import json

import zarr

from annchain_core import InputPaths, OutputPath, step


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
parses `out` as a field (in Python, the tuple `("obs", "n_detected")`) and passes it to `validate_params`, which takes
the parameters it names as keywords, and to the step:

```python
# src/mysteps/__init__.py
import anndata as ad
import numpy as np

from annchain_core import step


def _check(out: tuple) -> None:
    if out[0] != "obs" or len(out) != 2:
        raise ValueError(f"out is an obs column, got {list(out)}")


@step("mysteps:add_detected", reads={"adata": [["layers", None]]}, writes={"adata": ["out"]}, validate_params=_check)
def add_detected(adata: ad.AnnData, *, out: tuple, min_count: float = 1):
    """The number of genes with at least ``min_count`` counts in X, per cell, as the obs column ``out``."""
    return {"out": np.asarray((adata.X >= min_count).sum(axis=1)).ravel()}
```

In Python, put the registered step in a plan. Only the requested column comes back.

```python
from annchain_core import InputPaths, Plan

from annchain import load
from mysteps import add_detected

result = Plan(
    {"cells": InputPaths("data/cells.zarr")},
    [
        {"step": load, "inputs": {"source": "cells"}, "fields": [["layers", None]]},
        {"step": add_detected, "inputs": {"adata": "adata"}, "out": ["obs", "n_detected"], "min_count": 2},
    ],
    returns={"adata": [["obs", "n_detected"]]},
).run()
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
dependencies = ["annchain"]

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
