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
from annchain.types import DASK_CSR, SCIPY_CSR
from annchain_anndata import X

FILTERED = ("layers", "filtered")


@step("example:add_filtered", reads={"adata": [X]}, writes={"adata": [FILTERED]}, default="scipy")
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
    accepts={"adata": {X: SCIPY_CSR}},
    produces={"adata": {FILTERED: SCIPY_CSR}},
)
def _(adata, *, min_count):
    adata.layers["filtered"] = _filter(adata.X, min_count)


@implementation(
    add_filtered,
    name="dask",
    accepts={"adata": {X: DASK_CSR}},
    produces={"adata": {FILTERED: DASK_CSR}},
)
def _(adata, *, min_count):
    x = adata.X
    adata.layers["filtered"] = x.map_blocks(_filter, min_count, meta=csr_matrix((0, 0), dtype=x.dtype))
```

The step’s body is only its docstring; the code is in the implementations. An implementation takes the step’s
parameters, without their defaults. `meta` tells dask that each block of the result is a CSR matrix. The `dask`
implementation adds a dask graph; anndata computes it when a write step writes the field.

Which implementation runs is named, never guessed from the data: `impl:` in a plan, `impl=` in a direct call, else the
step’s `default`, else its only implementation. A step with several implementations and no `default` needs `impl`.
Implementation names are per step; a package adding one to another package’s step prefixes it, as in `rapids:gpu`.

```python
from annchain import PathReference
from annchain_anndata import load

adata = load(PathReference("cells.zarr"), fields=[X])
add_filtered(adata)  # scipy, the default
lazy = load(PathReference("cells.zarr"), fields=[X], lazy=[X])
add_filtered(lazy, impl="dask")
```

`accepts` and `produces` map each input (and new output) to forms, per field or for the whole value. A field key is a
field tuple such as `X`, or the name of a field parameter such as `"use"`. Forms are one ID or a tuple of them
(`(SCIPY_CSR, DASK_CSR)` accepts either); `ANY` accepts or produces anything. Either may also be a callable that takes
the parameters and returns the mapping, as `anndata:add_materialized` does to produce the form its `form` parameter
names.

## Loads decide the form, the planner checks it

A load is a step that reads paths and makes a new object. Its `stored` hook tells the planner, from metadata alone,
which fields that object will have and in which forms; the load’s parameters decide the forms. The planner compares
each field’s forms with what every later step accepts for it, before any data is read.

The AnnData plugin’s `anndata:load` reads each field into memory unless its `lazy` list names it (a dask array) or its
`backed` list does (left on disk); which fields can be read which way is in the
[annchain-anndata README](https://github.com/theislab/annchain-anndata#readme). This plan loads X lazily, as a dask
array of CSR blocks, and runs the `dask` implementation:

```yaml
inputs: {cells: cells.zarr}
steps:
  - {step: "anndata:load", inputs: {source: cells}, fields: [[layers, null]], lazy: [[layers, null]]}
  - {step: "example:add_filtered", inputs: {adata: adata}, impl: dask}
  - {step: "anndata:write", inputs: {adata: adata}, target: filtered.zarr, fields: [[layers, filtered]]}
```

Without `impl: dask` the default runs, and the plan is refused before anything is read:

```text
step 2 (example:add_filtered/scipy): input 'adata': 'adata'[layers, null] is ('annchain:dask-scipy-csr',), expected ('annchain:scipy-csr',)
```

With `backed: [[layers, null]]` both implementations are refused, since neither accepts `anndata:csr-dataset`. A
field without declared forms is passed in whatever form it has.

`example:add_filtered` is defined in a Python module, so this plan runs from Python once the module is imported
(`Plan.load("chain.yml").run()`). For `annchain chain` to find a step, its package lists it under the `annchain.steps`
entry point group, the entry point named like the step.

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
the whole value. A path reaches a step as a `PathReference` and the step opens it, so how it is opened is a checked
parameter. Data leaves through a step with a `Target` parameter:

```python
import json

import zarr

from annchain import ANY, PathReference, Target, implementation, step
from annchain.types import ZARR_ARRAY


@step("example:open_array", outputs={"array": zarr.Array})
def open_array(source: PathReference, *, path: str):
    """The array at ``path`` in the zarr store ``source``, read-only."""


@implementation(open_array, name="zarr", accepts=ANY, produces={"array": ZARR_ARRAY})
def _(source, *, path):
    return zarr.open_array(source.path, mode="r", path=path)


@step("example:total", outputs={"total": float})
def total(array: zarr.Array):
    """The sum of ``array``."""


@implementation(total, name="zarr", accepts={"array": ZARR_ARRAY}, produces=ANY)
def _(array):
    return float(array[...].sum())


@step("example:save_total")
def save_total(total: float, *, target: Target):
    """``total`` as a JSON file."""


@implementation(save_total, name="json", accepts=ANY, produces=ANY)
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

[map-blocks]: https://docs.dask.org/en/stable/generated/dask.array.Array.map_blocks.html
