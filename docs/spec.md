# annchain specification

Version 0.4, draft, December 2026.

This document states what annchain guarantees and what it requires of the steps it runs: how types, fields and forms
are declared, where data passes as files and where in memory, in which form a step receives it, who converts it, and
what an implementation of a step must satisfy. The design document explains why; this one says what must hold. Where
they disagree, this one wins.

annchain reuses the scverse stack rather than defining its own: AnnData elements are what anndata reads and writes,
data on disk reaches streaming steps as dask arrays from anndata’s lazy reader, and steps compute with scanpy,
fast-array-utils and dask. Where this document leaves something to those libraries, it behaves as they do.

## 1. Conventions

The key words MUST, MUST NOT, SHOULD, SHOULD NOT and MAY are to be read as in RFC 2119. Section 9.2 is not normative.
Appendix A lists the choices this draft makes.

The core package, `annchain`, knows no data library. What this document says about AnnData is the `annchain-anndata`
package’s.

## 2. Terms

- **Type**: the Python class a step's input or output is annotated with. A class registered with fields is
  **fielded**; any other class is **opaque** (§3.1).
- **Field**: a tuple path into a value of a fielded type, such as `("obsm", "pca")`. **Element**: the value at a field.
- **Form**: a namespaced ID with a predicate that recognizes one representation of an element or opaque value, such
  as `annchain:scipy-csr` (§3.3).
- **Object**: a value known in a plan by a name.
- **Step**: a registered contract: its data inputs and their types, the fields it reads and adds, its new outputs and
  its parameters (§5.1). **Implementation**: a named function that does the step's work, with the forms it accepts
  and produces (§5.2).
- **Load step**: a step that takes paths (`PathReference` inputs) and returns a new object. **Write step**: a step
  with a `Target` parameter, a path it writes.
- **Plan**: inputs and steps, run in memory in one process. **Chain**: plans in order, linked by paths: a later plan
  loads what an earlier plan writes. **Target**: a path a write step writes. **Intermediate**: a field or object a
  plan makes that no write step writes.
- **Engine**: the code that runs steps: a plan run, or a direct call of a step (a plan of that one step). **Planner**:
  the code that checks a plan or chain before anything runs.

## 3. Types, fields and forms

Three things describe what a step gets, at two levels:

- A **type** is what kind of object a data input is, by its Python class (`ad.AnnData`), named in the step's
  annotation. A type may have **fields**, its parts (`[layers, null]` for X), which a step's `reads` and `writes`
  name. The step, the contract every implementation shares, is written in types and fields.
- A **form** is how one field's element, or a whole value without fields, is held when the step gets it: a CSR
  matrix in memory (`annchain:scipy-csr`), a dask array of CSR blocks (`annchain:dask-scipy-csr`), a handle on disk.
  A form is only an ID and a test on a value; no annotation names it. Implementations of one step differ in the
  forms they accept and produce, and the planner checks that each field reaches a reader in a form it accepts.

`ALL_FIELDS`, the empty field, is a field (the whole value), not a form.

### 3.1 Types

- A type is registered with `register_type(cls, name=..., fields=...)`. `name` MUST be namespaced
  (`anndata:anndata`); a class MUST NOT be registered under two names. `cls` may be a generic alias such as
  `list[ad.AnnData]`. A subclass of a registered class is of that type.

- `fields` is an object with the `Fields` protocol, the only one a type implements:
  - `parse(f)`: a field from the type's notation, such as a JSON list; it raises on anything else;
  - `fields(value)`: every field of `value` and its element, without loading data;
  - `select(value, fields)`: a new value holding only `fields` (prefixes included), its arrays shared but read-only;
  - `put(value, field, element)`: add `element` to `value` as `field`.

  It MAY also define `holds(value)`, whether a value is of the type, for classes `isinstance` cannot check. The
  protocol does no I/O: loading and writing are steps.

- A class registered without `fields`, or not registered, is opaque: a step gets the value whole, and forms apply to
  the whole value. `pandas.DataFrame` is opaque.

- When an annotation is not registered, the `annchain.types` entry points are loaded once, so a package can register
  its types on import.

### 3.2 Fields

- A field is a tuple. A prefix holds every field under it: reading `("obsm",)` reads every `obsm` field. `ALL_FIELDS`, the
  empty tuple, is the whole value.
- **Collections** are registered explicitly:
  `register_type(list[ad.AnnData], name="anndata:list", fields=Collection(list, ad.AnnData))`, and the same for a
  `dict`. A field declared on a collection, such as `[obsm, pca]`, means that field of every member. A step on a
  collection gets the whole collection; the engine never runs a step once per member, and a step taking the member type refuses a
  collection. An error about a missing field names the member.
- **AnnData** (`annchain-anndata`): a field is `anndata.acc`'s JSON list `[slot, key]`, `slot` one of `obs`, `var`,
  `obsm`, `varm`, `obsp`, `varp`, `layers`, `uns`, and `key` a non-empty string, or `null` with `layers` only,
  meaning X. `[slot]` is every field of that slot. In chain files and on the command line (both YAML) a field MUST be
  a list; in Python an `anndata.acc` reference MAY be given instead, and a reference into part of an element
  (`A.obsm["pca"][:, 0]`) means the whole element. A string such as `"obsm.pca"` MUST be refused.
- An **array element** is an AnnData element that is an array (numpy, scipy sparse, dask, zarr, a sparse dataset):
  X, a layer, or an `obsm`, `varm`, `obsp` or `varp` entry. Every other element (`obs` and `var` columns, `uns`
  entries, DataFrames under `obsm`) is a **metadata element**.
- A mask is an `obs` or `var` field of numpy dtype `bool`. The implementation taking it MUST refuse anything else,
  pandas' nullable `boolean` included (`annchain-anndata`'s `mask` helper does). The planner does not check it.

### 3.3 Forms

- A form is registered with `register_form(name, predicate)`; `name` MUST be namespaced. The predicate MUST NOT load
  data. A value may match several forms.
- Forms are written as their IDs, in Python as in YAML: `accepts={"adata": {"use": ("annchain:numpy",
  "annchain:scipy-csr")}}`. An unknown ID MUST be refused when the step is bound.
- Built-in forms: `annchain:numpy`, `annchain:scipy-csr`, `annchain:scipy-csc` (matrix or array) in memory;
  `annchain:dask-numpy`, `annchain:dask-scipy-csr`, `annchain:dask-scipy-csc`, dask arrays of numpy, CSR or CSC
  blocks; `annchain:zarr-array`. `annchain-anndata` adds `anndata:csr-dataset` and `anndata:csc-dataset`, anndata's
  backed sparse datasets.
- Forms are checked per field: an implementation's forms for a field apply to every element under it.

## 4. Storage

The core knows no storage format: how a path is read or written is a step’s.

- Data MUST enter a plan only through load steps and leave it only through write steps. The engine reads and writes no
  data itself.
- A path reaches a step as a `PathReference`: one path, or several read as one. The step opens it, so how it is
  opened is a step parameter.
- A target MUST NOT exist when the plan is checked. Every target is written once and never changed. A plan MUST NOT
  write to its inputs.
- The engine MUST stage each target next to its path and publish it only once the plan's last step has succeeded
  (§8.6).

How AnnData is stored, and what its load and write steps read and write, is the AnnData plugin’s: see the
[annchain-anndata README](https://github.com/theislab/annchain-anndata#readme).

## 5. Steps

### 5.1 Declaration

```python
import anndata as ad

from annchain import step
from annchain.types import Field


@step("example:add_pca", reads={"adata": ["use", "mask_obs"]}, writes={"adata": ["out", ["varm", "{out[1]}"]]})
def add_pca(adata: ad.AnnData, *, use: Field, out: Field, n_comps: int = 50, mask_obs: Field | None = None):
    """PCA of ``use`` fitted on the ``mask_obs`` rows: the projection into ``out``, the loadings into ``varm``."""
```

- A step's body MUST be only a docstring (or `...`, `pass`); `@step` refuses any other code.
- Its positional parameters are its **data inputs**. Each MUST be annotated with a type; a union is an unregistered
  type, so a step takes it whole. Annotations are evaluated when the step is first checked, so they may name classes
  imported later.
- Its keyword-only parameters are its **parameters**. One annotated `Target` is a path it writes; one annotated
  `list[...]` or `tuple[...]` holds several fields.
- `reads` and `writes` give, per fielded input, the fields it reads and adds. An entry is a parameter name (its value
  is a field, `None` for none, or for a list parameter several), a template list formatted with the parameters
  (`["varm", "{out[1]}"]`), a callable taking the parameters and returning fields, or `ALL_FIELDS`. Naming an opaque input
  in `reads` or `writes` MUST be refused.
- `outputs` are **new outputs**, by name: an opaque class; `(class, fields)` for a fielded class, its fields given as
  in `reads`; or `same_as(input)`, a new object with exactly the fields of that input. A new output MUST NOT be named
  like an input; a step adds fields to an input with `writes`.
- `check` gets the bound parameters and raises on a bad combination, so the planner reports it before any data is
  read. `stored`, for a load step with one new
  output, gets the step's inputs as path references and its parameters, and returns the fields of the new output and
  their forms from metadata alone.
- Step names MUST be namespaced (`anndata:add_pca`). Registering a name twice from different functions MUST be
  refused. A package exposes its steps through the `annchain.steps` entry point group, each entry point named like
  its step.

### 5.2 Implementations

- `@implementation(step, name=..., accepts=..., produces=...)` registers an implementation. Its parameters MUST be
  the step's, without defaults.
- `accepts` and `produces` are both required. Each maps inputs (for `produces`, inputs written to and
  new outputs) to forms: per field (`{"adata": {"use": "annchain:scipy-csr"}}`, the key a field or a field parameter's name), or
  for the whole value (`{"runs": RUNS}`), as one form ID or a tuple of them. Either the whole mapping or one input's
  entry MAY be a callable taking the parameters and returning it. A field outside the step's reads or writes, an
  unknown form ID, or two forms for one field MUST be refused when the step is bound.
- An input, output or field left out of `accepts` or `produces` takes or makes any form; `accepts={}` checks nothing.
- The implementation that runs is the one the plan names (`impl:`). Only a step with a single implementation MAY be
  used without `impl`.

### 5.3 Calling convention

An implementation is called as `fn(*inputs, **params)`: the inputs positionally, in the step’s order, then the
parameters, defaults filled in, field parameters parsed to fields and each `Target` parameter as a `Target` whose
`path` is the staged path.

- A fielded input is a new value holding only the input's declared reads (§5.4). An AnnData input holds the input's
  obs and var names and exactly those fields. The implementation adds each declared write by assigning into it:
  `adata.obsm["pca"] = ...`, `adata.X = ...`.
- An opaque input is the value itself.
- New outputs are returned: nothing (`None`) when there are none, the object when there is one, a dict from output
  name to object when there are several.

### 5.4 What the engine guarantees

Before the call, the engine MUST check that each input is of its declared type, that every declared read exists, that
no declared write exists yet, and that every element under a field with accepted forms has one of them.

What a step is given is shared where that is safe and copied where it is not (AnnData):

- NumPy arrays and the buffers of in-memory sparse matrices are shared as read-only views.
- DataFrames, Series, dicts and lists are deep copies: a change in place is lost rather than refused.
- Dask arrays, zarr arrays and sparse datasets are passed as they are. Implementations MUST treat them as read-only.
- A whole-object read is the same: the step gets every field, shared or copied as above, not a copy of the object. A
  whole-object read of an AnnData with `.raw` MUST be refused.

### 5.5 What an implementation guarantees

An implementation:

1. MUST add exactly its declared writes and nothing else, and return exactly its declared new outputs, each of its
   declared type with exactly its declared fields;
2. MUST NOT remove or replace an element it was given, or change obs or var names;
3. MUST NOT change an element it was given in place, including structural changes to a sparse matrix (an assignment
   at a structural zero, sorting its indices); one that needs another layout copies first;
4. MUST give each written element and new output in a form it declares for it;
5. MUST read only its inputs and parameters (a load opens the paths it is given, a write writes its targets) and MUST
   NOT keep references to its inputs after returning. A written element or new output MAY share memory with what the
   step was given (an AnnData view of an input, an input array as a new layer).

Scanpy functions that add fields of their own are called on arrays or scratch objects.

After each call the engine MUST check 1, 2 (removed or replaced elements) and 4 on every input and output, and refuse a
violation with an error naming the step, before adding anything to the plan’s objects. It then adds the new fields to
the input objects. 3 is refused where the element is a read-only view, and has no effect where it is a copy. Changed
obs or var names have no effect: only the new fields are added back. 5 cannot be checked.

## 6. Data passing

### 6.1 Files and memory

  | between                | data passes                                                  | decided by |
  | ---------------------- | ------------------------------------------------------------ | ---------- |
  | two plans              | as files: an earlier plan’s targets, loaded by a later plan  | the chain  |
  | two steps of one plan  | in memory: the plan’s objects, given to each step as in §5.4 | the engine |
  | a load and its readers | in memory, in the forms the load reports (§6.2)              | the plan   |

- A plan MUST write nothing but its targets, and those only after its last step has succeeded. Intermediates are not
  written.
- A later plan reads an earlier plan's results only through the earlier plan's targets. Where data passes as a file is
  therefore decided by where the chain's plans begin and end.
- A field passed across a plan boundary comes back as anndata's reader returns it, which may differ in type from what
  was written (a `csr_array` is read back as a `csr_matrix`).

### 6.2 Loading

A load is any step that reads `PathReference` inputs and makes one new output. Its `stored` hook gets the paths
and the step’s parameters, and returns the fields of that output and their forms, from metadata alone.

- When the plan is checked, the planner calls `stored` on the paths that exist and checks the result: a field the load
  declares that is not stored MUST be refused, and each field's forms are checked against later readers (§6.3).
- The load's parameters decide the forms; the planner checks them and chooses nothing for the readers. A lazy reader
  MAY read its source more than once.
- The AnnData plugin's load reads each field into memory, lazily as a dask array, or left on disk, per its `lazy` and
  `backed` parameters: see the [annchain-anndata README](https://github.com/theislab/annchain-anndata#readme).

### 6.3 Forms at handoff

- The planner knows the forms of an in-memory input's elements (by their predicates), of a load's fields (§6.2) and of
  fields a step declares it produces. It MUST refuse a field whose known forms share none with a later reader's
  accepted forms.
- Forms the planner cannot know (a field whose forms an implementation leaves out, fields of an earlier plan's targets) are checked when
  the reading step runs (§5.4).
- A field with no declared accepted forms is passed in the form it has, a dask array or a backed handle included.
- An implementation that declares several forms for a field MUST handle each, and give the same result for each,
  within the tolerance it documents (for example by using the same solver: scanpy's PCA picks another default solver
  for dask input than for numpy).
- Rechunking is the implementation's responsibility (§7). See [typed implementations](typed_implementations.md).

### 6.4 Lifetime and memory

- An object loaded or made in a plan stays in memory until the plan ends. The engine MUST NOT keep a plan's objects
  after it ends, so each plan boundary of a chain frees what nothing else holds.
- A plan's peak memory is about what it loads, plus what its steps add, plus the largest step's working memory. The
  engine does not bound it; the chain's author bounds it by placing plan boundaries and by loading fields lazily or
  backed for implementations that accept those forms.
- An in-memory input gets the fields steps add, as a direct call adds them. If a plan fails part-way, earlier additions
  remain in those objects; a rerun needs fresh inputs.

### 6.5 Writing

- A write step writes its target to the staged path it is given, in the format it documents; the engine MUST NOT
  convert elements on the way.
- Write steps run in plan order like any other step; a lazy field is computed when a write step writes it, so its
  sources MUST stay readable until then.
- The AnnData plugin's write: see the [annchain-anndata README](https://github.com/theislab/annchain-anndata#readme).

## 7. Conversions

The engine converts no value. Conversion belongs to a step: an implementation MAY convert its own input, or a plan MAY
use a separate step, such as `anndata:add_materialized`, to read a lazy or backed field into memory once for several
readers. A step that converts SHOULD document the cost, such as loading a whole field or changing its sparse layout.

## 8. Plans and chains

### 8.1 Plans

- A plan is `inputs` and `steps`. An input is a path, or a list of paths read as one (a `PathReference`), or, in
  Python, a value in memory. Relative paths, of inputs and targets, are relative to the plan file (in Python, to
  the plan's `folder`).
- A plan step names its `step`, binds each data input to an object (`inputs`), MAY rename new outputs (`outputs`, by
  default their own names), MAY name its implementation (`impl`), and gives its parameters.
- A plan written to YAML MUST refuse in-memory inputs and steps defined in `__main__`, since it could not run
  elsewhere.

### 8.2 Checking

- A plan MUST be checked in full before any of its steps runs, and a chain before any of its plans runs, from
  declarations and store metadata; no element is read.
- The planner MUST refuse a plan in which:
  - an input path does not exist and no earlier plan writes it;
  - a parameter is unknown or missing, or fails the step's `check`;
  - an implementation is unknown, or several exist and none is named;
  - a step input is unbound, bound to no object, or bound to an object of another type (such as a path bound to an
    AnnData input), or one object is bound to two inputs of a step;
  - a step reads a field no input or earlier step provides, or writes one that exists;
  - a known form is not accepted (§6.3);
  - a new output takes a name in use;
  - a load lists a field that is not stored;
  - a target exists, or is written twice in the chain.
- The planner SHOULD report every problem at once; it MAY stop at the first problem within one step's parameters.

### 8.3 Names

- A name means one object within a plan; a new output MUST NOT take a name in use.
- Each plan has its own names. Plans are linked only by paths.

### 8.4 Chains

- A chain is plans in order. When the chain is checked as a whole, a plan's input may be a path an earlier plan's
  target will hold; a load of it sees the fields that target's write step takes, plus what its `stored` hook reports
  for the paths that exist. A read of anything else MUST be refused.
- A single plan of a chain (`annchain chain --plan`) is checked alone, so its inputs MUST exist. A workflow engine
  that stages files elsewhere replaces a plan's inputs (`--input`) and targets (`--target`).

### 8.5 Reruns

- Targets are written once. The planner MUST refuse a plan with a target that exists, before anything runs; removing
  the target is how a user asks for a rerun.
- Whether a plan needs to run again is the workflow's to decide, not the engine's: run each plan as one workflow task
  (`annchain chain --plan`) and let the workflow skip tasks whose inputs and parameters did not change (Nextflow's
  `-resume`).
- Settings that do not change results (chunk sizes, thread counts) belong in dask's or anndata's configuration, not in
  step parameters, where a workflow would see a different task.

### 8.6 Failure

- A plan whose step fails publishes nothing; its staged targets are removed.
- A plan whose publishing fails MUST remove every target of that plan already published, and any staged one, before
  raising. Earlier plans of the chain keep their targets.

## 9. Implementations and backends

### 9.1 Several implementations of one step

- Every implementation of a step shares its contract (inputs, reads, writes, new outputs, parameters and defaults);
  only the forms differ.
- A plan step without `impl` runs the step's only implementation; once another package adds one, the plan must name
  it. When a named implementation is
  not registered, every `annchain.steps` entry point is loaded, so a package can add implementations to another
  package's step.
- The planner MUST refuse an unknown implementation and check forms where they are known (§6.3); the engine MUST check
  the forms it finds when each step runs. [Typed implementations](typed_implementations.md) shows the forms and checks.
- Given the same inputs in the same form, an implementation MUST return, for every array element it writes, the
  same element type (dense or sparse, its format) and dtype as the step's other implementations, and values within a tolerance the
  step documents per field (for PCA: each component equal up to sign, within a stated rtol and atol). A step with
  several implementations MUST have a test that runs every installed one on the same inputs and checks this.

### 9.2 Expected fit of what is not designed (not normative)

- **GPU**: a device form (CuPy arrays, or dask arrays of CuPy blocks) can be registered, produced by a step and passed
  to later steps that accept it. This needs the type rule of §9.1 relaxed to "the other implementations' type, on
  the device". Read-only cannot be enforced on device.
- **Compiled code in the same process** (Rust through PyO3 and rust-numpy, C++): the Python function is the
  implementation and receives the forms of §3.3; borrowing arrays read-only and releasing the GIL is its business.
- **A separate program** fits as a step that takes paths and `Target` parameters and runs the program on them. Since
  targets are published only when a plan ends, it reads only paths that exist when its plan starts, so within a chain
  it starts a plan.

## Appendix A. Choices this draft makes

Each could reasonably go the other way.

- Data enters and leaves only through steps, so how a path is read or written is a checked parameter.
- The engine never changes dtype, sparse layout or chunking (§7).
- The implementation is named in the plan, not chosen by what is installed or by the forms
  a load gives (§9.1), so a chain gives the same result on every machine.
