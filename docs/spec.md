# annchain specification

Version 0.8, draft, December 2026.

This document states what annchain guarantees and what it requires of the steps it runs: how types and fields
are declared, where data passes as files and where in memory, how a step receives it, who converts it, and
what a step must satisfy. annchain takes data to data; training (which writes model folders)
and plots and reports are out of scope, a project’s own commands reading what annchain writes.

annchain reuses the scverse stack rather than defining its own: AnnData elements are what anndata reads and writes,
data on disk reaches streaming steps as dask arrays from anndata’s lazy reader, and steps compute with scanpy,
fast-array-utils and dask. Where this document leaves something to those libraries, it behaves as they do.

## 1. Conventions

The key words MUST, MUST NOT, SHOULD, SHOULD NOT and MAY are to be read as in RFC 2119. Sections 8.7 and 9 are not
normative. Appendix A lists the choices this draft makes, Appendix B what is still open.

annchain knows no AnnData. AnnData appears here in examples; its fields, load and write are the `annchain-anndata`
package’s, documented in its README.

## 2. Terms

- **Type**: the Python class a step's input or output is annotated with. A class registered with fields is
  **fielded**; any other class is **opaque** (§3.1).
- **Field**: a tuple path into a value of a fielded type, such as `("obsm", "pca")`. **Element**: the value at a field.
- **Object**: a value known in a plan by a name.
- **Step**: a registered function: its data inputs and their types, the fields it reads and adds, its new outputs and
  its parameters, its body the code that runs (§5.1).
- **Load step**: a step whose data inputs are all paths, `InputPaths` or a path type (§3.1), and that makes one new
  output. **Write step**: a step
  with an `OutputPath` parameter, a path it writes.
- **Field parameter**: a parameter whose value names fields (§5.1). **Bound parameters**: a step's parameters with
  defaults filled in, field parameters parsed to fields and target paths made absolute. A step is **bound** when a
  plan step's parameters are resolved this way; that is where declarations are checked.
- **Plan**: inputs and steps, run in memory in one process. **Chain**: plans in order, linked by paths: a later plan
  loads what an earlier plan writes. **Target**: a path a write step writes, its `OutputPath` parameter.
  **Intermediate**: a field or object a plan makes that no write step writes.
- **In-memory input**: a plan input given as a Python value rather than as paths (§8.1).
- **Engine**: the code that runs steps: a plan run, or a direct call of a step (a plan of that one step). **Planner**:
  the code that checks a plan or chain before anything runs.

## 3. Types and fields

- A **type** is what kind of object a data input is, by its Python class (`ad.AnnData`), named in the step's
  annotation. A type may have **fields**, its parts (X, written `[layers, null]` for AnnData, §3.2), which a step's
  `reads` and `writes` name. A step's declaration is written in types and fields.
- How an element is held (a CSR matrix in memory, a dask array of CSR blocks, a handle on disk) is not part of a
  type, and annchain does not track it: a step that cares checks the elements it is given (§5.2). A plugin MAY name
  such representations and give its steps helpers to check them.

### 3.1 Types

- A type is registered with `register_type(cls, name=..., handler=...)`. `name` MUST be namespaced
  (`anndata:anndata`); a class MUST NOT be registered under two names, nor a name for two classes (§5.1). A subclass
  of a registered class is of that type.

- `handler` is an object with the `FieldHandler` protocol (from `annchain.fields`):
  - `parse(f)`: a field from the type's notation, such as a JSON list; it raises on anything else;
  - `fields(value)`: every field of `value` and its element, without loading data;
  - `select(value, fields)`: a new value holding only `fields` (prefixes included), its arrays shared but read-only;
  - `put(value, field, element)`: add `element` to `value` as `field`.

  A `ReadOnlyFieldHandler` has all but `put`. A step MUST NOT write to a type registered with one, such as a path type.

  The protocol does no I/O: loading and writing are steps.

- A **path type** is a subclass of `InputPaths` registered with a handler, such as `annchain-anndata`'s `AnnDataPaths`.
  Its `fields(paths)` lists the fields the files hold, each element saying how the field is stored, from metadata
  only; it raises on files that cannot be read as one value (for AnnData, a store of another shape than
  its base, or a field in two stores). Its `select(paths, fields)` returns the paths, and raises on a read the files
  cannot give (a whole AnnData with `.raw`). Its handler is read-only, with no `put`. A load step MAY read those elements to refuse
  a read the storage does not allow. An input annotated with a path type takes plain
  `InputPaths`, as a plan file gives them, as that type.

- A class registered without `handler`, or not registered, is opaque: it has no fields, and a step gets the value
  whole. `pandas.DataFrame`, for example, is opaque unless a package registers it with a handler.

- When an annotation is not registered, the `annchain.types` entry points are loaded once, so a package can register
  its types on import.

### 3.2 Fields

- A field is a non-empty tuple. A prefix holds every field under it: reading `("obsm",)` reads every `obsm` field, and
  MUST be refused when there is none. There is no field for the whole value: `[]` as a field MUST be refused, and
  "every field" is `None` (§4) or `reads_all`. A handler's `select(value, fields)` gets `None` for every field.
  A field a step declares it writes or outputs may be a prefix: the planner lets a later read under it pass, and the
  run checks it. `Field` and `FieldHandler` are in `annchain.fields`.
- A data input annotated `dict[str, T]` is a **collection**: it takes several objects of type `T`, its **members**. A
  plan binds it to `{member: object}`, such as `inputs: {parts: {plate1: p1, plate2: p2}}`; a direct call takes a
  dict of values. The step gets a dict, member name to value. A field declared on a collection, such as
  `[obsm, pca]`, is that field of every member, and a write adds it to every member; a single member cannot be
  addressed. An error about a field names the member, `parts[plate1]`. `SameFieldsAs` MUST NOT name a
  collection. Nothing is registered for a collection; there is no list form.

## 4. Storage

The engine knows no storage format: how a path is read or written is a step’s.

- Data on disk MUST enter a plan only through load steps and leave it only through write steps; in Python a plan MAY
  also take in-memory inputs (§8.1). The engine reads and writes no data itself.
- A path reaches a step as an `InputPaths`, or as the path type the step's input is annotated with (§3.1): one path,
  or several read as one. The step opens it, so how it is opened is a step parameter.
- A target MUST NOT exist when the plan is checked, unless it is marked `overwrite` (`{path: ..., overwrite: true}`,
  `OutputPath(path, overwrite=True)`): then the engine removes what is there just before the step that writes it runs,
  never earlier, so a plan that fails before that step leaves it as it was. Every other target is written once and
  never changed. A plan MUST NOT write to its inputs.

## 5. Steps

### 5.1 Declaration

```python
import anndata as ad

from annchain import step
from annchain.fields import Field


@step(
    "example:add_pca",
    reads={"adata": ["use", "mask_obs"]},
    writes={"adata": ["out", ["varm", "{out[1]}"]]},
)
def add_pca(adata: ad.AnnData, *, use: Field, out: Field, n_comps: int = 50, mask_obs: Field | None = None):
    """PCA of ``use`` fitted on the ``mask_obs`` rows: the projection into ``out``, the loadings into ``varm``."""
    ...  # the code that runs (§5.3)
```

- A step's body is the code that runs; there is no other.

- `step`, `inputs` and `outputs` are reserved, since a plan step or a call uses them; a step with a parameter or data
  input of these names MUST be refused.

- Its positional parameters are its **data inputs**. Each MUST be annotated with a type; a union is an unregistered
  type, so a step takes it whole. Annotations are evaluated when the step is first checked, so they may name classes
  imported later.

- Its keyword-only parameters are its **parameters**. Each parameter annotated `OutputPath` or `OutputPath | None` is a
  **target**, a path the step writes; a step MAY have several, and `None` writes nothing.

- `reads` and `writes` give, per fielded input, a list of the fields it reads and adds; a fielded input not named in
  `reads` is read whole, and so is one named in `reads_all`, whose fields named in `reads` must still be there. An
  entry is:
  - a parameter name, making that parameter a **field parameter**: its value is parsed by the type's handler. A field
    parameter annotated `list[...]` or `tuple[...]` holds several fields and arrives as a tuple of them; any other,
    bare `list` and unannotated included, holds one field. `None` names none;
  - or a template list formatted with the bound parameters (`["varm", "{out[1]}"]`).

  Any other entry, a callable or a name that is no parameter included, MUST be refused when the step is declared:
  every field a step touches follows from a field parameter or a template. Naming an opaque input in `reads` or
  `writes` MUST be refused.

- A parameter annotated `list[Field]` is a field parameter too, read or written or not, such as a load's `lazy`: its
  value is parsed by the handler of the step's fielded inputs. When they are of several types, the step MUST name it
  in `reads` or `writes` instead.

- `outputs` are **new outputs**, by name: a class (a fielded class alone: its fields are known once the step runs, and
  are not checked); `(class, fields)` for a fielded class with exactly those fields, given as in `reads`; or
  `SameFieldsAs(input)`, a new object with exactly the fields the step reads of that input, of its class,
  or `(class, SameFieldsAs(input))` of another (a load's output, from its path input). `SameFieldsAs(input,
  drop=param)` leaves out the fields a `list[Field]` parameter (not `| None`) names, and those under them. That input
  MUST have fields: of plain `InputPaths` or an opaque input, give the class alone. A new output MUST NOT be named like an input; a step adds fields to an input with `writes`.

- `validate_params`, optional, takes as keywords the bound parameters it names (all of them with `**kwargs`), before
  templates are formatted, and raises on a bad combination; the planner reports whatever it raises as a problem of
  that step, before any data is read. A name that is not a parameter of the step MUST be refused when the step is
  declared.

- A parameter annotated `list[Field] | None` that is `None` names every field; `[]` names none. One annotated
  `list[Field]` MUST refuse `None`. A single `Field` that is `None` names none. A list parameter that is `None` MUST
  NOT name what a step writes.

- Step names MUST be namespaced (`anndata:add_pca`). A name is registered once per process: registering a step or a
  type under a name already registered MUST be refused, even by the same definition run again. A package
  exposes its steps through the `annchain.steps` entry point group, each entry point a module that registers steps; `annchain list` (`installed_steps()`) shows what is installed,
  and `get_step(name)` finds one, loading the group if the step is not registered yet.
  The CLI uses only the public API: `annchain bind` prints `Step.bind(params)`, and `annchain check` prints
  what each step reads and writes, from `Chain.check()`.

- A step's name SHOULD say what kind of step it is: `add_*` only adds fields; a plain verb (`select`, `concat`,
  `load`, `write`) makes a new object or moves data in or out.

### 5.2 Representations

- How an element is held (a NumPy array, a SciPy sparse matrix, a dask array, a backed handle) is not part of its
  field, and the planner does not track it: it checks fields and parameters only.
- A step that takes only some representations checks them at the start of its body and raises before it computes
  anything. A step that checks nothing takes its inputs in whatever form they have.

### 5.3 Calling convention

A step is called as `fn(*inputs, **params)`: the inputs positionally, in the step’s order, then the
parameters, defaults filled in, field parameters parsed to fields and each `OutputPath` parameter as an `OutputPath`
whose `path` is the target. A field parameter holding several fields arrives as a tuple.

- A fielded input is a new value holding only the input's declared reads (§5.4). An AnnData input holds the input's
  obs and var names and exactly those fields. The step adds each declared write by assigning into it:
  `adata.obsm["pca"] = ...`, `adata.X = ...`.
- An opaque input is the value itself.
- New outputs are returned: nothing (`None`) when there are none, the object when there is one, a dict from output
  name to object when there are several.

### 5.4 What a step is given

Before the call, the engine MUST check that each input is of its declared type, that every declared read exists and
that no declared write exists yet.

What a step is given is shared where that is safe and copied where it is not; the type’s handler decides (`select`,
§3.1). For AnnData:

- NumPy arrays and the buffers of in-memory sparse matrices are shared as read-only views.
- DataFrames, Series, dicts and lists are deep copies: a change in place is lost rather than refused.
- Dask arrays, zarr arrays and sparse datasets are passed as they are. Steps MUST treat them as read-only.
- A whole-object read is the same: the step gets every field, shared or copied as above, not a copy of the object. A
  whole-object read of an AnnData with `.raw` MUST be refused.

### 5.5 What a step guarantees

A step:

1. MUST add exactly its declared writes and nothing else, and return exactly its declared new outputs, each of its
   declared type with exactly its declared fields;
2. MUST NOT remove or replace an element it was given, or change obs or var names;
3. MUST NOT change an element it was given in place, including structural changes to a sparse matrix (an assignment
   at a structural zero, sorting its indices); one that needs another layout copies first;
4. MUST read only its inputs and parameters (a load opens the paths it is given, a write writes its targets) and MUST
   NOT keep references to its inputs after returning. A written element or new output MAY share memory with what the
   step was given (an AnnData view of an input, an input array as a new layer).

Scanpy functions that add fields of their own are called on arrays or scratch objects.

After each call the engine MUST check 1 and 2 (removed or replaced elements) on every input and output, and refuse a
violation with an error naming the step, before adding anything to the plan’s objects; a declared write the step did
not add is a violation of 1. It then adds the new fields to the input objects. 3 is refused where the element is a
read-only view and has no effect where it is a copy; a change in place to an opaque input, or to a dask or zarr array,
cannot be checked and persists, for later steps and the caller alike. Changed obs or var names have no effect: only
the new fields are added back. 4 cannot be checked.

## 6. Data passing

### 6.1 Files and memory

  | between                | data passes                                                  | decided by            |
  | ---------------------- | ------------------------------------------------------------ | --------------------- |
  | two plans              | as files: an earlier plan’s targets, loaded by a later plan  | the chain             |
  | two steps of one plan  | in memory: the plan’s objects, given to each step as in §5.4 | the engine            |
  | a load and its readers | in memory, as the load reads them (§6.2)                     | the load’s parameters |

- A plan MUST write nothing but its targets, and the missing parent folders of its targets. Intermediates are not
  written.
- A later plan reads an earlier plan's results only through the earlier plan's targets. Where data passes as a file is
  therefore decided by where the chain's plans begin and end.
- A field passed across a plan boundary comes back as anndata's reader returns it, which may differ in type from what
  was written (a `csr_array` is read back as a `csr_matrix`).

### 6.2 Loading

A load step’s (§2) input is a path type (§3.1), and its new output is `SameFieldsAs` that input.

- When the plan is checked, the planner lists the fields of the paths that exist with the type's handler, and takes
  the fields of paths an earlier plan has yet to write from that plan (§8.4). A load reading a field the files lack is
  refused as any read is (§8.2). A load of plain `InputPaths` has fields unknown until it runs, and its readers are
  checked then.
- The load's parameters decide how each field is read (into memory, lazily, backed); the engine chooses nothing.
  The planner does not know how a load holds what it makes; a reader that cannot take it raises when it runs (§5.2).
  A lazy reader MAY read its source more than once.

### 6.3 Representations at handoff

- A step is passed each field as it is, a dask array or a backed handle included; the engine never converts (§5.2).
- A step that takes several representations of a field MUST handle each, and give the same result for each, within
  the tolerance it documents (for example by using the same solver: scanpy's PCA picks another default solver for
  dask input than for numpy).
- Rechunking, like any conversion, is the step's (§7). See [checks](checks.md).

### 6.4 Lifetime and memory

- An object loaded or made in a plan stays in memory until the last step that reads it, then the engine drops it.
  What the plan returns (§8.1) is taken after the last step that makes or writes to it and kept to the end; a chain
  drops it when that plan ends. The engine holds nothing else after a plan ends, so what nothing else holds is freed
  as the plan runs.
- An in-memory input gets the fields steps add, as a direct call adds them. If a plan fails part-way, earlier additions
  remain in those objects; a rerun needs fresh inputs.

### 6.5 Writing

- A write step writes its target to the path it is given, in the format it documents; the engine MUST NOT
  convert elements on the way.
- A write step MUST NOT replace an existing path: it creates its target so that an existing one fails, e.g. with
  `os.mkdir` or `open(path, "x")`. The engine checks each target again just before its step runs, and removes an
  `overwrite` target there; only the write itself can close the gap between that check and the write.
- Write steps run in plan order like any other step; a lazy field is computed when a write step writes it, so its
  sources MUST stay readable until then.

## 7. Conversions

The engine converts no value, and changes no chunking. Conversion belongs to a step: a step MAY convert its own input, or a plan MAY
use a separate step, such as `anndata:add_materialized`, to read a lazy or backed field into memory once for several
readers. A step that converts SHOULD document the cost, such as loading a whole field or changing its sparse layout.

## 8. Plans and chains

### 8.1 Plans

- A plan is `inputs`, `steps` and, optionally, `returns`. In YAML, on the command line, and in a plan given as a
  dict (`Plan.from_dict`, a `Chain` of dicts), every input is a path, or a list of paths read as one `InputPaths`.
  `Plan(...)` in Python takes each input as given: a file MUST be given as `InputPaths(...)`, and a string is a
  string.
- Relative paths of inputs and targets are relative to the plan file; in Python, to the plan's `folder`, by default the
  working directory when the plan is made. No other parameter is resolved as a path.
- A plan step names its `step`, binds each data input to an object (`inputs`), MAY rename new outputs (`outputs`, by
  default their own names), and gives its parameters.
- `returns` maps the names of objects to the fields `Plan.run()` returns of each, as the object is once the plan ends
  (`null`: the object itself), such as `returns: {hid_panel: [[layers, null], [obs]], scaler: null}`. A name is an
  input's, or a step's new output's after `outputs` renames it (§8.3). `Plan.run()` returns `{name: object}`, in the
  order `returns` names them. With `null` it is the object itself, so an in-memory input is the caller's own. With
  fields it is what the type's `select` gives a step's input (§5.4): a new object holding only those fields, whose
  data MAY be the original's, read-only: a caller copies what it writes to. An object of a path type or an opaque one
  is returned whole, with `null`. Without `returns`, `Plan.run()` returns nothing (`{}`): a plan that only writes
  files needs none. A direct call of a step is a plan of that step returning its new outputs. A chain, and
  `annchain chain`, drop what each plan returns; its `returns` is still checked.
- A plan written to YAML names every parameter, defaults included, so it runs the same after a default changes.
  Writing MUST refuse in-memory inputs, since the file could not run elsewhere; a default that YAML cannot hold is
  refused too. A plan file names its steps, so it reruns where they are registered: by an installed `annchain.steps`
  entry point, or by importing their module first. Checking refuses a step it cannot find, saying so.

### 8.2 Checking

- A plan MUST be checked in full before any of its steps runs, and a chain before any of its plans runs, from
  declarations and store metadata; no element is read.
- The planner MUST refuse a plan in which, at least:
  - an input path does not exist and no earlier plan writes it (a path inside an earlier target counts as not
    existing);
  - a parameter is unknown or missing, or fails the step's `validate_params`, or a path type's handler raises;
  - a step input is unbound, bound to no object, or bound to an object of another type (such as a path bound to an
    AnnData input), or one object is bound to two inputs of a step, or one in-memory value of a fielded type is given
    as two plan inputs;
  - a step reads a field no input or earlier step provides, or writes one that exists;
  - a new output takes a name in use, or two of a step's outputs take one name;
  - a target exists, is written twice in the chain, lies inside another target, or lies inside one of the plan's
    inputs;
  - `returns` names an object no input or step makes, fields of an opaque object or of paths, no fields, the empty
    field `[]`, or a field the object lacks once the plan ends. A field not known until the plan runs is checked
    right after the last step that makes or writes to the object, before later steps write their targets.
- The planner SHOULD report every problem at once; it MAY stop at the first problem within one step's parameters. A
  step that cannot be bound is skipped, so later steps and `returns` MAY report problems that follow from it, such as
  a missing object.
- Checking raises `PlanError`, a `ValueError`. Parameters other than field parameters and targets are checked only by
  the step's `validate_params`.

### 8.3 Names

- A name means one object within a plan; a new output MUST NOT take a name in use.
- Each plan has its own names. Plans are linked only by paths.

### 8.4 Chains

- A chain is plans in order. When the chain is checked as a whole, a plan's input may be a path an earlier plan's
  target will hold. A load of that path sees the fields the target's write step reads; a read of anything else MUST be
  refused. Where the write reads an object whose fields under a prefix are known only once it runs (an object of a
  load of plain `InputPaths`, or a new output declared as a fielded class alone), a read under that prefix passes and is
  checked when the later plan runs: a write of `[obsm]` of such an object lets a later load read `[obsm, pca]`.
- A path an earlier plan overwrites is taken to hold what that plan writes, not what it holds now.
- A load of several paths, some existing and some written by an earlier plan, sees both: the pending fields as above,
  and what the path type's handler lists for the paths that exist.
- When a write step has several targets or several fielded inputs, each of its targets is taken to hold every field
  the step reads. A later plan reading a field its target lacks then passes the chain's check, and is refused by its
  own check, which every plan runs on the real files before its first step.
- A single plan of a chain (`annchain chain --plan`) is checked alone, so its inputs MUST exist. A workflow engine
  that stages files elsewhere replaces a plan's inputs (`--input name=path`) and targets (`--target old=new`); the
  new paths are relative to the working directory, and `old` must be one of the plan's targets.

### 8.5 Reruns

- Targets are written once. The planner MUST refuse a plan with a target that exists, before anything runs; removing
  the target is how a user asks for a rerun.
- Whether a plan needs to run again is the workflow's to decide, not the engine's: run each plan as one workflow task
  (`annchain chain --plan`) and let the workflow skip tasks whose inputs and parameters did not change (Nextflow's
  `-resume`).
- A chain is not rerun whole after one of its plans fails: the earlier plans' targets exist, so the check refuses
  it. Run the remaining plans one by one (`--plan`).
- Settings that do not change results (chunk sizes, thread counts) belong in dask's or anndata's configuration, not in
  step parameters, where a workflow would see a different task.

### 8.6 Failure

- A plan whose step fails raises. Targets its earlier steps wrote stay, and a rerun refuses them until they are
  removed: cleaning up and retrying are the workflow engine's (a Nextflow task whose `--target` points into its work
  directory starts each retry in a fresh one).
  Earlier plans of the chain keep their targets.

### 8.7 Workflow engines (not normative)

A Nextflow pipeline of a project, for example:

```text
CHECK     annchain check chain.yml              in the driver, before any task is submitted
PREP      annchain chain -f chain.yml --plan P  one task per plan (per dataset or prep variant)
FIT       <project train command> stores=...    one task per spec and seed
```

- One task per plan: the data is read once and the plan's steps run in memory; a step is never a task. Split a chain
  into more plans for other resources or environments, when a step is too expensive to rerun, or to free memory.
- The driver checks the whole chain; each task checks its plan again on the staged files.
- Tasks stage bases and stores as symlinks on a filesystem every task sees; bases are never copied. Targets are written
  once and never changed, so the workflow's default cache keys are safe without hashing large files.
- The core installs in every model's environment (pyyaml, session-info2); `annchain-anndata`
  adds anndata, pandas, dask, zarr and h5py, and scanpy and scikit-learn with its `scanpy` extra. A plan whose steps
  need another environment runs there.
- One generic process running `annchain chain --plan` (with `--input` and `--target` for staged files) covers this;
  generating Nextflow modules from a chain is worth it only once chains have many plans.

## 9. Backends (not normative)

- A step is one function. One that takes a field in several representations (in memory, dask, backed) handles each in
  its body, its check refusing the rest; another backend, such as a GPU library, is another step (`rapids:add_pca`), which a plan
  names. Nothing chooses code by what is installed.
- **GPU**: device arrays (CuPy arrays, or dask arrays of CuPy blocks) can be made by a step and passed to later
  steps whose checks take them. Read-only cannot be enforced on device.
- **Compiled code in the same process** (Rust through PyO3 and rust-numpy, C++): the Python function is the step and
  receives its inputs as §5.3 gives them; borrowing arrays read-only and releasing the GIL is its business.
- **A separate program** fits as a step that takes paths and `OutputPath` parameters and runs the program on them. Since a
  plan's inputs must exist when it starts, it reads only paths written by an earlier plan, so within a chain it starts
  a plan.

## Appendix A. Choices this draft makes

Each could reasonably go the other way.

- Data enters and leaves only through steps, so how a path is read or written is a checked parameter.
- The engine never changes dtype, sparse layout or chunking (§7).
- A step is one function, never chosen by what is installed or by what a load gives (§9), so a chain runs the same
  code on every machine.
- annchain tracks fields, not how elements are held: a step checks what it is given, at plan time where the planner
  has the elements and always when it runs. A mismatch after a load is therefore found when the reader runs, not
  before the plan starts.

## Appendix B. Open

- **Inverse transforms**: an `inverse=` function per fitted step, or `annchain.invert(chain, field)`, to map predictions
  back through whitening, z-score and PCA.
- **File-valued parameters** (a model folder, a gene-mapping table): declared, so the planner checks they exist and a
  workflow stages and caches them. Needed for `add_embedding`, which applies a model folder to write `[obsm, out]`.
- **Resource and environment labels** per plan (`gpu`, `env=concept`) for workflow engines.
- **Value checks before running**, such as `add_mask` values among a column's categories, read from the file.
- **Shape checks**: declared shapes (`n_comps`, widths of `use` and `out`).
- **Writers for opaque values** (a DataFrame, a model): today a project writes one with its own write step.
- **Loading a collection** from several stores in one step: collections come from Python or from steps today.
- **The separator of inline chains**: `then`; `!` (as in gst-launch and GDAL) needs quoting in shells.
