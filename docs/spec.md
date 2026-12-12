# annchain specification

Version 0.7, draft, December 2026.

This document states what annchain guarantees and what it requires of the steps it runs: how types, fields and forms
are declared, where data passes as files and where in memory, in which form a step receives it, who converts it, and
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
- **Form**: a namespaced ID with a predicate that recognizes one representation of an element or opaque value, such
  as `annchain:scipy-csr` (§3.3).
- **Object**: a value known in a plan by a name.
- **Step**: a registered function: its data inputs and their types, the fields it reads and adds, its new outputs and
  its parameters, its body the code that runs (§5.1). **Check**: a step's optional function that refuses the forms of
  what it reads and gives the forms of what it writes (§5.2).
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

## 3. Types, fields and forms

Three things describe what a step gets, at two levels:

- A **type** is what kind of object a data input is, by its Python class (`ad.AnnData`), named in the step's
  annotation. A type may have **fields**, its parts (X, written `[layers, null]` for AnnData, §3.2), which a step's
  `reads` and `writes` name. A step's declaration is written in types and fields.
- A **form** is how one field's element, or a whole value without fields, is held when the step gets it: a CSR
  matrix in memory (`annchain:scipy-csr`), a dask array of CSR blocks (`annchain:dask-scipy-csr`), a handle on disk.
  A form is only an ID and a test on a value; no annotation names it. A step's check refuses the forms it cannot
  take and gives the forms of what it writes, and the planner passes them on to the checks of later steps.

`ALL_FIELDS`, the empty field, is a field (the whole value), not a form.

### 3.1 Types

- A type is registered with `register_type(cls, name=..., handler=...)`. `name` MUST be namespaced
  (`anndata:anndata`); a class MUST NOT be registered under two names, nor a name for two classes (§5.1). `cls` may
  be a generic alias such as `list[ad.AnnData]`. A subclass of a registered class is of that type.

- `handler` is an object with the `FieldHandler` protocol (from `annchain.fields`):
  - `parse(f)`: a field from the type's notation, such as a JSON list; it raises on anything else;
  - `fields(value)`: every field of `value` and its element, without loading data;
  - `select(value, fields)`: a new value holding only `fields` (prefixes included), its arrays shared but read-only;
  - `put(value, field, element)`: add `element` to `value` as `field`.

  A `ReadOnlyFieldHandler` has all but `put`. A step MUST NOT write to a type registered with one, such as a path type.

  It MAY also define `holds(value)`, whether a value is of the type, for classes `isinstance` cannot check. The
  protocol does no I/O: loading and writing are steps.

- A **path type** is a subclass of `InputPaths` registered with a handler, such as `annchain-anndata`'s `AnnDataPaths`.
  Its `fields(paths)` lists the fields the files hold, each element saying how the field is stored, from metadata
  only; it raises on files that cannot be read as one value (for AnnData, a store of another shape than
  its base, or a field in two stores). Its `select(paths, fields)` returns the paths, and raises on a read the files
  cannot give (a whole AnnData with `.raw`). Its handler is read-only, with no `put`. Files have no forms: a check
  is given the elements of a path input instead (§5.2). An input annotated with a path type takes plain
  `InputPaths`, as a plan file gives them, as that type.

- A class registered without `handler`, or not registered, is opaque: a step gets the value whole, and its forms are
  those of the field `ALL_FIELDS`, the whole value. `pandas.DataFrame`, for example, is opaque unless a package registers it with a handler.

- When an annotation is not registered, the `annchain.types` entry points are loaded once, so a package can register
  its types on import.

### 3.2 Fields

- A field is a tuple. A prefix holds every field under it: reading `("obsm",)` reads every `obsm` field, and MUST be
  refused when there is none. `ALL_FIELDS`, the empty tuple, is the whole value. `Field`, `ALL_FIELDS`, `FieldHandler` and `CollectionHandler` are in
  `annchain.fields`.
- **Collections** are registered explicitly:
  `register_type(list[ad.AnnData], name="anndata:list", handler=CollectionHandler(list, ad.AnnData))`, and the same
  for a `dict`. A field declared on a collection, such as `[obsm, pca]`, means that field of every member; a single
  member cannot be addressed, and a write adds the field to every member. A field read of an empty collection MUST be
  refused. A step on a collection gets the whole collection, and its field parameters as the members' fields, such as
  `("obsm", "pca")`; the engine never runs a step once per member, and a step taking the member type refuses a
  collection. An error about a missing field names the member.

### 3.3 Forms

- A form is registered with `register_form(name, predicate)`; `name` MUST be namespaced, and registering it again MUST be refused
  (§5.1). The predicate MUST NOT load data; this is not
  checked. A value may match several forms.
- Forms are written as their IDs, one or a tuple of them: a check returns `{"adata": {("obsm", "pca"):
  ("annchain:numpy", "annchain:scipy-csr")}}`. An unknown ID a check returns MUST be refused (§5.2).
- Built-in forms: `annchain:numpy`, `annchain:scipy-csr`, `annchain:scipy-csc` (matrix or array) in memory;
  `annchain:dask-numpy`, `annchain:dask-scipy-csr`, `annchain:dask-scipy-csc`, dask arrays of numpy, CSR or CSC
  blocks; `annchain:zarr-array`. A package registering a type adds its own, such as `anndata:csr-dataset`.
- Forms a check gives for a field hold for every element under it. The planner gives each field the forms given for
  its longest prefix; when the step runs, every element under a field given forms MUST have one of them.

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

- `reads` and `writes` give, per fielded input, the fields it reads and adds; a fielded input not named in `reads` is
  read whole. An entry is:
  - a parameter name, making that parameter a **field parameter**: its value is parsed by the type's handler. A field
    parameter annotated `list[...]` or `tuple[...]` (`X | None` counts as `X`) holds several fields and arrives as a
    tuple of them; any other, bare `list` and unannotated included, holds one field. `None` names none;
  - a template list formatted with the bound parameters (`["varm", "{out[1]}"]`);
  - or `ALL_FIELDS`.

  Any other entry, a callable or a name that is no parameter included, MUST be refused when the step is declared:
  every field a step touches follows from a field parameter or a template. Naming an opaque input in `reads` or
  `writes` MUST be refused.

- A parameter annotated `list[Field]` (`X | None` counts as `X`) is a field parameter too, read or written or not,
  such as a load's `lazy`: its value is parsed by the handler of the
  step's fielded inputs. When they are of several types, the step MUST name it in `reads` or `writes` instead.

- `outputs` are **new outputs**, by name: an opaque class; `(class, fields)` for a fielded class, its fields given as in
  `reads`; or `same_fields_as(input)`, a new object with exactly the fields the step reads of that input, of its class,
  or `(class, same_fields_as(input))` of another (a load's output, from its path input). That input MUST have
  fields: of plain `InputPaths` or an opaque input, `(class, [ALL_FIELDS])` says the fields are known once the step
  runs. A new output MUST NOT be named like an input; a step adds fields to an input with `writes`.

- `validate_params`, optional, gets the bound parameters before templates are formatted and raises on a bad combination; the
  planner reports whatever it raises as a problem of that step, before any data is read.

- `check`, optional, refuses the forms of what the step reads and gives the forms of what it writes (§5.2).

- Step names MUST be namespaced (`anndata:add_pca`). A name is registered once per process: registering a step, a
  form or a type under a name already registered MUST be refused, even by the same definition run again. A package
  exposes its steps through the `annchain.steps` entry point group, each entry point a module that registers steps; `annchain list` (`installed_steps()`) shows what is installed,
  and `get_step(name)` finds one, loading the group if the step is not registered yet.
  The CLI uses only the public API: `annchain bind` prints `Step.bind(params)`, and `annchain check` prints
  what each step reads and writes, from `Chain.check()`.

- A step's name SHOULD say what kind of step it is: `add_*` only adds fields; a plain verb (`select`, `concat`,
  `load`, `write`) makes a new object or moves data in or out.

### 5.2 Checks

- `check(params, inputs)` gets the bound parameters and, per data input, the forms of each field the step reads:
  `{input: {field: forms}}`, forms `None` where not known. Of an opaque input the one field is `ALL_FIELDS`; of a
  path input it gets each field's element instead (how the files hold it), since files have no forms.
- It raises to refuse what it is given. It returns the forms of what the step writes, `{input written or new output:
  {field: forms}}` with forms one ID or a tuple of them, or nothing; what it leaves out has no known form. What a step
  makes MAY follow what it is given (a selection holds its input's fields read into memory).
- The planner calls it once every input of the step is bound, and reports whatever it raises as a problem of that
  step. The engine calls it again on the values before the step runs. A check that returns anything but such a
  mapping, a key that is neither an input written nor a new output, or an unknown form ID MUST be refused, as a
  problem of the step.
- A step without a check takes and makes any form.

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
that no declared write exists yet, and run the step’s check on the forms it finds (§5.2).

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
4. MUST give each written element and new output in a form its check gives for it;
5. MUST read only its inputs and parameters (a load opens the paths it is given, a write writes its targets) and MUST
   NOT keep references to its inputs after returning. A written element or new output MAY share memory with what the
   step was given (an AnnData view of an input, an input array as a new layer).

Scanpy functions that add fields of their own are called on arrays or scratch objects.

After each call the engine MUST check 1, 2 (removed or replaced elements) and 4 on every input and output, and refuse a
violation with an error naming the step, before adding anything to the plan’s objects; a declared write the step did
not add is a violation of 1. It then adds the new fields to the input objects. 3 is refused where the element is a
read-only view and has no effect where it is a copy; a change in place to an opaque input, or to a dask or zarr array,
cannot be checked and persists, for later steps and the caller alike. Changed obs or var names have no effect: only
the new fields are added back. 5 cannot be checked.

## 6. Data passing

### 6.1 Files and memory

  | between                | data passes                                                  | decided by            |
  | ---------------------- | ------------------------------------------------------------ | --------------------- |
  | two plans              | as files: an earlier plan’s targets, loaded by a later plan  | the chain             |
  | two steps of one plan  | in memory: the plan’s objects, given to each step as in §5.4 | the engine            |
  | a load and its readers | in memory, in the forms the load reports (§6.2)              | the load’s parameters |

- A plan MUST write nothing but its targets, and the missing parent folders of its targets. Intermediates are not
  written.
- A later plan reads an earlier plan's results only through the earlier plan's targets. Where data passes as a file is
  therefore decided by where the chain's plans begin and end.
- A field passed across a plan boundary comes back as anndata's reader returns it, which may differ in type from what
  was written (a `csr_array` is read back as a `csr_matrix`).

### 6.2 Loading

A load step’s (§2) input is a path type (§3.1), and its new output `same_fields_as` that input.

- When the plan is checked, the planner lists the fields of the paths that exist with the type's handler, and takes
  the fields of paths an earlier plan has yet to write from that plan (§8.4). A load reading a field the files lack is
  refused as any read is (§8.2). A load of plain `InputPaths` has fields unknown until it runs, and its readers are
  checked then.
- The load's parameters decide the forms: its check maps how each field is stored to the form it is read in, and the
  planner passes those to the checks of later readers (§6.3), choosing nothing for them. A lazy reader
  MAY read its source more than once.

### 6.3 Forms at handoff

- The planner knows the forms of an in-memory input's elements (by their predicates), of a load's fields (§6.2) and of
  fields a step's check gives for what it writes. It MUST pass each reader's check the known forms of the fields it
  reads, and refuse the plan when the check raises.
- Forms the planner cannot know (a field whose forms a check leaves out, fields of an earlier plan's targets) are
  `None`, and checked when the reading step runs (§5.4).
- A step without a check is passed each field in the form it has, a dask array or a backed handle included.
- A step whose check takes several forms for a field MUST handle each, and give the same result for each, within the
  tolerance it documents (for example by using the same solver: scanpy's PCA picks another default solver for dask
  input than for numpy).
- Rechunking, like any conversion, is the step's (§7). See [forms and checks](forms.md).

### 6.4 Lifetime and memory

- An object loaded or made in a plan stays in memory until the last step that reads it, then the engine drops it,
  unless the last step makes it: `Plan.run()` returns the last step's new outputs. The engine holds nothing else
  after a plan ends, so what nothing else holds is freed as the plan runs.
- A plan's peak memory is about what it loads, plus what its steps add, plus the largest step's working memory. The
  engine does not bound it; the chain's author bounds it by placing plan boundaries and by loading fields lazily or
  backed for steps that take those forms.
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

- A plan is `inputs` and `steps`. In YAML, on the command line, and in a plan given as a dict (`Plan.from_dict`, a
  `Chain` of dicts), every input is a path, or a list of paths read as one `InputPaths`. `Plan(...)` in Python takes
  each input as given: a file MUST be given as `InputPaths(...)`, and a string is a string.
- Relative paths of inputs and targets are relative to the plan file; in Python, to the plan's `folder`, by default the
  working directory when the plan is made. No other parameter is resolved as a path.
- A plan step names its `step`, binds each data input to an object (`inputs`), MAY rename new outputs (`outputs`, by
  default their own names), and gives its parameters.
- A plan written to YAML names every parameter, defaults included, so it runs the same after a default changes.
  Writing MUST refuse in-memory inputs, and steps defined in `__main__`, since the file could not run elsewhere; a
  default that YAML cannot hold is refused too.

### 8.2 Checking

- A plan MUST be checked in full before any of its steps runs, and a chain before any of its plans runs, from
  declarations and store metadata; no element is read.
- The planner MUST refuse a plan in which, at least:
  - an input path does not exist and no earlier plan writes it (a path inside an earlier target counts as not
    existing);
  - a parameter is unknown or missing, or fails the step's `validate_params`, or a path type's handler raises;
  - a step input is unbound, bound to no object, or bound to an object of another type (such as a path bound to an
    AnnData input), or one object is bound to two inputs of a step;
  - a step reads a field no input or earlier step provides, or writes one that exists;
  - a step's check raises, or returns what §5.2 refuses (§6.3);
  - a new output takes a name in use, or two of a step's outputs take one name;
  - a target exists, is written twice in the chain, lies inside another target, or lies inside one of the plan's
    inputs.
- The planner SHOULD report every problem at once; it MAY stop at the first problem within one step's parameters. A
  step that cannot be bound is skipped, so later steps MAY report problems that follow from it, such as a missing
  object.
- Checking raises `PlanError`, a `ValueError`. Parameters other than field parameters and targets are checked only by
  the step's `validate_params`.

### 8.3 Names

- A name means one object within a plan; a new output MUST NOT take a name in use.
- Each plan has its own names. Plans are linked only by paths.

### 8.4 Chains

- A chain is plans in order. When the chain is checked as a whole, a plan's input may be a path an earlier plan's
  target will hold. A load of that path sees the fields the target's write step reads; a read of anything else MUST be
  refused. Where the write reads an object whose fields under a prefix are known only once it runs (an object of a
  load of plain `InputPaths`, or a new output declared `(class, [ALL_FIELDS])`), a read under that prefix passes and is
  checked when the later plan runs: a write of `[obsm]` of such an object lets a later load read `[obsm, pca]`.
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
- The core installs in every model's environment (fast-array-utils, numpy, pyyaml, session-info2); `annchain-anndata`
  adds anndata, pandas, dask, zarr and h5py, and scanpy and scikit-learn with its `scanpy` extra. A plan whose steps
  need another environment runs there.
- One generic process running `annchain chain --plan` (with `--input` and `--target` for staged files) covers this;
  generating Nextflow modules from a chain is worth it only once chains have many plans.

## 9. Backends (not normative)

- A step is one function. One that takes several forms of a field (in memory, dask, backed) handles each in its body,
  its check saying which; another backend, such as a GPU library, is another step (`rapids:add_pca`), which a plan
  names. Nothing chooses code by what is installed.
- **GPU**: a device form (CuPy arrays, or dask arrays of CuPy blocks) can be registered, made by a step and passed to
  later steps whose checks take it. Read-only cannot be enforced on device.
- **Compiled code in the same process** (Rust through PyO3 and rust-numpy, C++): the Python function is the step and
  receives the forms of §3.3; borrowing arrays read-only and releasing the GIL is its business.
- **A separate program** fits as a step that takes paths and `OutputPath` parameters and runs the program on them. Since a
  plan's inputs must exist when it starts, it reads only paths written by an earlier plan, so within a chain it starts
  a plan.

## Appendix A. Choices this draft makes

Each could reasonably go the other way.

- Data enters and leaves only through steps, so how a path is read or written is a checked parameter.
- The engine never changes dtype, sparse layout or chunking (§7).
- A step is one function, never chosen by what is installed or by the forms a load gives (§9), so a chain runs the
  same code on every machine. Forms are checked by a step's own optional check, not declared per field.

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
