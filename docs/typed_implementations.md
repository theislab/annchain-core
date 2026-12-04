# Typed implementations

A step’s `reads` and `writes` describe its fields. Implementations declare the
representations they accept and produce. Use the same `anndata()` helper for both
ports. The plan’s `write:` still specifies which results to save at the end.

```python
from annchain import X, anndata, implementation, register_implementation, step
from annchain.types import DASK_CSR, SCIPY_CSR

SCALED = ("layers", "scaled")


@step(
    "add_scaled",
    inputs={"adata": anndata(reads=[X])},
    outputs={"adata": anndata(writes=[SCALED])},
)
def scale(adata):
    adata.layers["scaled"] = adata.X * 2


register_implementation(
    scale,
    accepts={"adata": {X: SCIPY_CSR}},
    produces={"adata": {SCALED: SCIPY_CSR}},
)


@implementation(
    scale,
    name="stream",
    priority=10,
    accepts={"adata": {X: DASK_CSR}},
    produces={"adata": {SCALED: DASK_CSR}},
)
def scale_stream(adata):
    adata.layers["scaled"] = adata.X * 2
```

A field selector is a field tuple or a declared field parameter name such as
`"use"`. A representation is a registered ID or a tuple of alternatives.
Fields without an explicit declaration retain the eager interface. Use `register_implementation` for the reference function and `@implementation` for alternatives.
Replace former `backed=True` declarations with accepted forms for the affected
matrix fields, for example `accepts={"adata": {"use": CPU_ARRAYS + DASK_FORMS}}`.

With no `impl:` in a plan step, AnnChain tries directly matching implementations
in descending priority order. Ties prefer the reference, then implementation
name. Known downstream form mismatches can rule candidates out. `impl: stream`
selects the named implementation explicitly. The planner checks declared edges
where it has enough information, and execution validates the bound values and
the implementation’s outputs. A Dask field may pass the graph to another
lazy reader, or be computed once at its first eager CPU reader. A known CPU
Dask block type can materialize to its corresponding eager form. The prototype
does not schedule GPU transfers or layout changes.

## Registered ports and Zarr sources

Register an application type with a namespaced ID and a predicate that checks
the value without loading its payload. Use `port(type_id)` for a named object
passed directly between steps. For example, a provider can register the format
of its sorted-run manifest and declare it as an output on one step and an input
on the next. A port can list several type IDs, and each implementation can
narrow those types with an entry such as `accepts={"runs": RUNS_TYPE}`.

A type may also register an `opener(path)`. The built-in Zarr openers use
read-only mode:

```yaml
inputs:
  root: {type: 'annchain:zarr-group', path: runs.zarr}
steps:
  - {step: read_runs, inputs: {root: root}}
```

Typed ports and lazy fields can be passed inside a plan. The current target
writers still require eager AnnData or DataFrame outputs. Typed inputs opened
by path do not have resume fingerprints yet. Provider-defined durable writers,
GPU forms and transfers, and optional output requests are outside this prototype.
