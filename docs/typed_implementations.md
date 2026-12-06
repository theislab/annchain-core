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
    accepts={"adata": {X: DASK_CSR}},
    produces={"adata": {SCALED: DASK_CSR}},
)
def scale_stream(adata):
    adata.layers["scaled"] = adata.X * 2
```

A field selector is a field tuple or a declared field parameter name such as
`"use"`. A representation is a registered ID or a tuple of alternatives.
Fields without an explicit declaration retain the eager interface. Use `register_implementation` for the reference function and `@implementation` for alternatives.
Binding the implementation resolves selectors and checks port names, type IDs,
and which fields the contract allows. Optional field parameters set to `None`
are skipped.
Replace former `backed=True` declarations with accepted forms for the affected
matrix fields, for example `accepts={"adata": {"use": CPU_ARRAYS + DASK_FORMS}}`.

A plan step with alternatives must name an implementation using `impl:`, for
example `impl: stream` or `impl: reference`. A standalone run uses `--impl`.
A standalone run checks and executes a one-step plan. It requires fresh paths
for the step’s outputs.
A step with only its reference implementation can omit the choice. A direct
Python call to the decorated function runs the reference. The planner checks
known handoffs between the selected implementations. When several steps read
a field, at least one declared output form must work for all of them. Execution
validates the actual values. Named typed ports pass their values directly and
use explicit steps for conversions. A Dask field may pass the graph to another
lazy reader, or be computed once at its first eager CPU reader. A known CPU
Dask block type can materialize to its corresponding eager form. The prototype
does not schedule GPU transfers or layout changes.

For an input, `accepts={"adata": {X: DASK_CSR}}` requires a Dask array with
SciPy CSR blocks. An eager SciPy CSR value cannot satisfy that declaration.
Use `(SCIPY_CSR, DASK_CSR)` if the implementation handles both. If it also
accepts an AnnData sparse dataset handle from `open_view()`, include
`CSR_DATASET` or `CSC_DATASET` for the supported layout. For stored inputs,
AnnChain chooses the load mode from the encoding and the readers’ declarations.
Zarr can supply Dask fields or backed handles for field reads. H5AD supplies
eager fields. Whole-object reads can use Dask but require a copyable AnnData.

## Registered ports and Zarr sources

Register an application type with a namespaced ID and a predicate that checks
the value without loading its payload. Use `typed(type_id)` for a named object
passed directly between steps. For example, a provider can register the format
of its sorted-run manifest and declare it as an output on one step and an input
on the next. `port()` is an alias for `typed()`. A typed port can list several
type IDs, and each implementation can
narrow those types with an entry such as `accepts={"runs": RUNS_TYPE}`.

A type may also register an `opener(path)`. The built-in Zarr openers use
read-only mode:

```yaml
inputs:
  root: {type: 'annchain:zarr-group', path: runs.zarr}
steps:
  - {step: read_runs, inputs: {root: root}}
```

### Opener options

Register one opener per type. Declare any per-input options as keyword
arguments and pass them with `kwargs` on the typed source.

```yaml
inputs:
  runs:
    type: myproject:sorted-runs-v1
    path: runs.txt
    kwargs:
      delimiter: "\t"
```

This calls the registered opener as `open_runs(Path("runs.txt"), delimiter="\t")`.
The same mapping works in `run_step()` and in
`annchain run STEP --input runs '{"type":"myproject:sorted-runs-v1","path":"runs.txt","kwargs":{"delimiter":"\t"}}'`.
If `kwargs` is omitted, the opener receives only the path. A later plan can
also give options when opening an earlier plan’s typed output, for example
`{plan: prepare, kwargs: {delimiter: "\t"}}`. Opener options are part of the
source declaration and may be recorded in output metadata.

### Writing typed artifacts

Register `writer(value, path)` alongside the predicate and, for reading the
artifact back, `opener(path)`. The writer receives a temporary path with
the requested filename. It creates one file or directory there. AnnChain
publishes it only after the writer succeeds. Bundle any referenced files under
that directory and store relative paths in manifests.

```python
RUNS = register_type("example:sorted-runs-v1", is_runs, opener=open_runs, writer=write_runs)
```

In a plan, write a new typed port using `write: {runs: runs.bundle}`. The
selected implementation must produce one registered type with a writer. A
later plan can refer to it via `inputs: {runs: {plan: prepare}}`. Standalone
execution uses `annchain run make_runs -o runs=runs.bundle`. Pass
`--input runs example:sorted-runs-v1 runs.bundle` to a standalone consumer,
or omit the type if its implementation accepts exactly one.

Typed artifact targets are written once. Automatic resume and source
fingerprints for typed artifacts are outside this prototype.

## Writing and lifetime

AnnData writes fields to Zarr. This includes Dask arrays, which AnnData
computes when it writes the target. The planner checks that a whole typed
artifact has a registered writer. AnnData checks field values during the
staged write, and a failure rolls back the plan’s targets.

AnnData can coerce a Zarr group inside a list or tuple in `uns` into its
member names. The engine rejects this specific case.

Lazy graphs may borrow read-only data. Keep their sources readable and unchanged
through their last consumer. A caller that keeps a lazy value returned by
`Plan.run()` must keep its sources available for as long as it uses that value.
Providers of custom ports own any resource cleanup their values require.

A custom typed port can carry a block stream inside a plan. The provider can
return an iterable whose `__iter__` opens the source and yields
`(start, stop, block)` as the consumer asks for rows. For example, register a
wrapper for CSR row blocks and declare it on both steps. A generator object
can serve one consumer. For multiple consumers, return a wrapper that creates
a fresh generator for each iteration. The provider owns block validation and
resource cleanup. To hand off between plans, write the blocks to a store and
pass a durable reference.

An async iterator also works. The plan connects the steps, and the final
consumer pulls items through them as it iterates. Providers manage resource
cleanup for async generators as well.

Resume compares the recorded plan and input information. The user must invalidate
existing targets after changing implementation code or its environment when the
results should be recomputed.
