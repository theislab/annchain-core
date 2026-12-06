# Typed implementations

A step declares the fields it reads and adds. Its implementations declare the
forms they accept and produce. The plan’s `write:` selects what to save.

## One step, two implementations

Both implementations remove counts below 2. The decorated function, named
`scipy`, filters one SciPy CSR matrix. The Dask implementation uses [`map_blocks`][map-blocks] to apply
the same filter to each CSR block.

```python
from scipy.sparse import csr_matrix

from annchain import X, anndata, implementation, register_implementation, step
from annchain.types import DASK_CSR, SCIPY_CSR

FILTERED = ("layers", "filtered")


def filter_counts(block):
    result = block.copy()
    result.data[result.data < 2] = 0
    result.eliminate_zeros()
    return result


@step(
    "add_filtered",
    inputs={"adata": AnnDataPort(reads=[X])},
    outputs={"adata": AnnDataPort(writes=[FILTERED])},
    impl="scipy",
)
def add_filtered(adata):
    adata.layers["filtered"] = filter_counts(adata.X)


register_implementation(
    add_filtered,
    accepts={"adata": {X: SCIPY_CSR}},
    produces={"adata": {FILTERED: SCIPY_CSR}},
)


@implementation(
    add_filtered,
    name="stream",
    accepts={"adata": {X: DASK_CSR}},
    produces={"adata": {FILTERED: DASK_CSR}},
)
def add_filtered_stream(adata):
    x = adata.X
    meta = csr_matrix((0, 0), dtype=x.dtype)
    adata.layers["filtered"] = x.map_blocks(filter_counts, meta=meta)
```

Here `meta` describes the output block type and dtype. The step returns a
Dask graph. A Dask reader can consume the graph directly. A reader requiring
in-memory CSR can use a new field added by `add_materialized`. AnnData
computes the graph when writing a Zarr target.

Use `impl: stream` or `impl: scipy` in a plan, or `--impl` in a standalone
run. Without `impl`, and in a direct Python call, the decorated function runs,
so a plugin that adds an implementation to a step changes no existing plan.
Implementation names are per step; a plugin adding one to another package’s
step can prefix it, as in `rapids:gpu`.

Forms can be a single ID or a tuple. For example, `(SCIPY_CSR, DASK_CSR)`
accepts either form. Use `CSR_DATASET` for a backed CSR handle from
`open_view()`. A field selector can be a tuple such as `X` or a field
parameter name such as `"use"`. Omitting `accepts` passes the available form
through, including a Dask array or a backed handle. Declare an in-memory form
if your implementation needs one. Omitting `produces` leaves an output
unchecked, lazy or not; a later reader that declares a form checks it at
handoff, and anndata computes a lazy value when writing it.
See [forms and conversion rules](spec.md#63-forms).

To share one conversion among several readers, add a materialization step and
bind those readers to its new field:

```yaml
- step: annchain:add_materialized
  inputs: {adata: cells}
  use: [layers, filtered]
  out: [layers, filtered_csr]
  form: 'annchain:scipy-csr'
```

The planner checks declared forms directly. A step can also accept Dask or
backed inputs and compute just the part it needs.

## Load an AnnData explicitly

Start a file-based plan with `load_anndata`. It loads the fields listed in
`fields` and keeps both axis indices. Use `impl: memory` (the default) for
in-memory fields or `impl: backed` for array handles from Zarr.

```yaml
inputs:
  file: {type: 'annchain:path-reference', path: cells.zarr}
steps:
  - step: annchain:load_anndata
    impl: backed
    inputs: {source: file}
    outputs: {adata: cells}
    fields:
      - {field: [layers, null], form: 'annchain:csr-dataset'}
      - [obs, sample]
```

With a form specified, the loader checks the store encoding before reading
the field. A bare layer address uses the forms supported by the selected
implementation. Metadata fields load in memory. An explicit form can also
request backing for arrays in slots such as `obsm`.

Python callers who already have an AnnData can bind it as `cells` and start
with the first analysis step. Existing path inputs that refer to AnnData
stores use the same underlying reader.

## Whole typed values

Register a namespaced type ID and a predicate that recognizes values without
loading their payload. Declare whole values with `TypedPort(TYPE)`.
`TypedPort()` is an alias for `TypedPort()`. An implementation can narrow a port
with several forms to the subset it supports.

```python
from annchain import register_type

RUNS = register_type("example:sorted-runs-v1", is_runs, opener=open_runs, writer=write_runs)
```

An opener receives a path and optional keyword arguments. The source below
calls `open_runs(Path("runs.txt"), delimiter="\t")`. The same mapping works
in `run_step()` and as the value after the input name in `annchain run --input`.
Source options may be recorded in standalone output metadata.

```yaml
inputs:
  runs:
    type: example:sorted-runs-v1
    path: runs.txt
    kwargs: {delimiter: "\t"}
```

Use `write: {runs: runs.bundle}` to save a typed output. Its implementation
must declare one produced form with a writer. The writer creates a file or
directory at a temporary path, and AnnChain publishes it on success. A later
plan reads it with `{plan: prepare}` and can add `kwargs` for the opener.

A future explicit opener step could accept a typed path reference from an
earlier step, such as a path selected from a manifest, and return a read-only
Zarr group. It could reuse the registered Zarr opener and take its options as
step parameters. Today, paths supplied at the plan boundary use the typed
source mapping above.

The same port can pass an iterable or async iterator between steps in one
plan. The consumer pulls items and the provider manages cleanup. A generator
serves one consumer. For multiple consumers, return a re-iterable object.

## Lifetime and persistence

Keep sources of lazy outputs readable until the final consumer or write
finishes. AnnData handles field writes and AnnChain rolls back failed plan
writes. Targets are written once. See [rerun and failure
rules](spec.md#84-reruns).

[map-blocks]: https://docs.dask.org/en/stable/generated/dask.array.Array.map_blocks.html
