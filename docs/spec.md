# annchain specification

Version 0.9, draft, December 2026.

annchain runs plans: steps over named objects, each step declaring which fields it reads and which
it adds. This document states what annchain guarantees and what it requires of the steps it runs: how types and
fields are declared, where data passes as files and where in memory, how a step receives its data, who converts it,
and what a step must satisfy.

annchain takes data to data. Training, which writes model folders, and plots and reports are out of scope: a project’s
own commands read what annchain writes.

annchain reuses the scverse stack rather than defining its own. AnnData elements are what anndata reads and writes;
data on disk reaches streaming steps as dask arrays from anndata’s lazy reader; steps compute with scanpy,
fast-array-utils and dask. Where this document leaves something to those libraries, annchain behaves as they do.

The key words MUST, MUST NOT, SHOULD, SHOULD NOT and MAY are to be read as in RFC 2119. Sections marked “not
normative” and notes marked **Why** explain and give examples; they set no requirements. Appendix A lists the choices
this draft makes, Appendix B what is still open.

annchain itself knows nothing about AnnData. AnnData appears here in examples; its type, fields, load and write
are the `annchain` package’s, documented in its README.

## 1. Overview (not normative)

A plan that loads two fields of an AnnData, fits a PCA, and writes the result to a new zarr store:

```yaml
inputs: {cells: cells.zarr}
steps:
  - {step: "anndata:load", inputs: {source: cells}, fields: [[layers, null], [var, shared]], lazy: [[layers, null]]}
  - {step: "anndata:add_pca", inputs: {adata: adata}, use: [layers, null], mask_var: [var, shared], out: [obsm, pca]}
  - {step: "anndata:write", inputs: {adata: adata}, target: pca.zarr, fields: [[obsm, pca], [varm, pca], [uns, pca]]}
```

- The plan has one input, `cells`, a path.
- `anndata:load` is a load step. It reads two **fields** of `cells` into a new **object**, `adata`: X (written
  `[layers, null]`), lazily as a dask array, and the `var` column `shared`.
- `anndata:add_pca` reads X and `[var, shared]` of `adata`, and adds `[obsm, pca]`, `[varm, pca]` and `[uns, pca]` to
  it.
- `anndata:write` is a write step. It writes three of those fields to `pca.zarr`, the plan's **target**.

Before anything runs, the planner checks the plan as a whole: `cells.zarr` exists and holds both fields, every field a
step reads is there when it runs, nothing a step adds exists already, `pca.zarr` does not exist, and every parameter is
known. A later plan can load `[cells.zarr, pca.zarr]` as one AnnData; plans linked this way form a **chain**.

What annchain guarantees, in short:

1. A plan, or a chain, is checked as a whole before anything runs, from declarations and file metadata (§6).
2. A step borrows only the fields it declares it reads (§4.8). It MUST NOT modify them (§4.10).
3. A step returns its declared writes. The engine checks and applies them (§6.2).
4. Files enter through loads and leave through writes (§3.3). In memory, a plan leaves its inputs unchanged and
   exposes results through `returns` (§3.5–3.6).
5. The engine itself converts no data: conversion is done by steps, and by the type's handler where it selects or puts
   fields (§4.9).

## 2. Terms

Each term is defined here once; the section in brackets holds its rules.

**Data**

- **Type**: the Python class a step's data input or new output is annotated with, such as `ad.AnnData` (§5).
- **Field**: a named part of a value of a type. The engine holds it as a non-empty tuple path such as `("obsm", "pca")`
  (§4.2); a step gets it as the type's field object (§4.4). A plan writes it in the type's notation, for AnnData a JSON
  list such as `[obsm, pca]` (§5.2). **Element**: the value at a field.
- **Fielded type**: a type registered with a field handler, so it has fields. **Opaque type**: any other class; a step
  gets its values whole (§5.1).
- **Field handler**: the object that parses, lists and selects the fields of a fielded type (§5.2).
- **Path type**: a fielded type whose values are paths: a subclass of `InputPaths` registered with a read-only handler,
  so the planner can list the fields files hold, from metadata, before a load reads them (§5.3).
- **Object**: a value known in a plan by a name.
- **Collection**: a data input that takes several objects of one type, its **members** (§4.7).

**Steps**

- **Step**: a registered function. It declares its data inputs and their types, the fields it reads and adds, its new
  outputs and its parameters; its body is the code that runs (§4.1).
- **Data input**: a positional parameter of a step, an object it is given. **Parameter**: a keyword-only parameter.
- **Field parameter**: a parameter whose value names fields (§4.4).
- **Target**: a path a step writes, given as an `OutputPath` parameter (§3.3).
- **New output**: an object a step makes and returns, as opposed to fields it adds to an input (§4.5).
- **Load step**: a step whose data inputs are all paths (`InputPaths` or a path type) and that makes one new output.
  **Write step**: a step with an `OutputPath` parameter (§4.11).
- **Bound parameters**: a step's parameters as a plan step gives them, with defaults filled in, field parameters parsed
  to fields and target paths made absolute. A step is **bound** when its parameters are resolved this way; that is
  where its declarations are checked.

**Plans**

- **Plan**: inputs and steps, run in memory in one process (§3.1).
- **In-memory input**: a plan input given as a Python value rather than as paths.
- **Intermediate**: a field or object a plan makes that it neither returns nor writes to a target.
- **Chain**: plans in order, linked by paths: a later plan loads what an earlier plan writes (§3.8).
- **Engine**: the code that checks and runs plans.
  **Planner**: the code that checks a plan or chain before anything runs (§6).

## 3. Plans and chains

For anyone who writes a plan, in YAML, on the command line or in Python.

### 3.1 Plans

- A plan is `inputs`, `steps` and, optionally, `returns` (§3.5).
- In YAML, on the command line, and in a plan given as a dict (`Plan.from_dict`, a `Chain` of dicts), every input is a
  path, or a list of paths read as one `InputPaths`.
- `Plan(...)` in Python takes each input as given: a file MUST be given as `InputPaths(...)`, and a string is a string.
  A plan in Python MAY also take in-memory inputs.
- A plan step names its `step`, binds each data input to an object (`inputs`), MAY rename the step's new outputs
  (`outputs`; by default they keep their own names), and gives the step's parameters.
- Relative paths of inputs and targets are relative to the plan file; in Python, to the plan's `folder`, by default the
  working directory when the plan is made. No other parameter is resolved as a path.

### 3.2 Names

- A name means one object within a plan. A new output MUST NOT take a name in use.
- Each plan has its own names. Plans are linked only by paths (§3.8).

### 3.3 Storage and targets

- The engine knows no storage format and reads and writes no data itself: how a path is read or written is a step's
  business.
- Data on disk MUST enter a plan only through load steps and leave it only through write steps (§4.11).
- A plan MUST write nothing but its targets, and the missing parent folders of its targets. Intermediates are not
  written.
- A plan MUST NOT write to its inputs.
- A target MUST NOT exist when the plan is checked, unless it is marked `overwrite`: `{path: ..., overwrite: true}` in
  YAML, `OutputPath(path, overwrite=True)` in Python. The engine then removes what is there just before the step that
  writes it runs, never earlier, so a plan that fails before that step leaves it as it was.
- Every other target is written once and never changed.

### 3.4 Where data passes

  | between                | data passes                                                  | decided by            |
  | ---------------------- | ------------------------------------------------------------ | --------------------- |
  | two plans              | as files: an earlier plan’s targets, loaded by a later plan  | the chain             |
  | two steps of one plan  | in memory: the plan’s objects, given to each step as in §4.8 | the engine            |
  | a load and its readers | in memory, as the load reads them (§4.11)                    | the load’s parameters |

- A later plan reads an earlier plan's results only through the earlier plan's targets. Where data passes as a file is
  therefore decided by where the chain's plans begin and end.
- A field passed across a plan boundary comes back as anndata's reader returns it, which may differ in type from what
  was written (a `csr_array` is read back as a `csr_matrix`).

### 3.5 What a plan returns

- `Plan.run()` always returns a dict, including for a single step or a single result. Without `returns` it returns `{}`.
- `returns` maps object names to the fields to keep, in result order. A name can refer to an input or a new output
  after renaming. For example, `returns: {cells: [[obs, split], [obsm, pca]], model: null}`.
- `null` (`None` in Python) keeps the whole final value. Paths and opaque values take only `null`. A list keeps
  just the selected fields, including fields under a prefix (§5.2). Both forms return a separate container for
  a caller's writable fielded input, even when every field is selected. Storage can be shared. Copy shared data
  before modifying it.
- A chain checks each plan's `returns` and discards its in-memory results.

### 3.6 Execution state and memory

- Writes belong to the run. Before adding fields to a caller's object, the engine MUST make a private container,
  even if a step returned that object under a new name. The caller's fields stay unchanged on success and failure.
  Files already written are not rolled back.
- After each step, drop finished objects from the run. Keep fields needed by later steps, overwrite checks or
  `returns`. A prefix keeps its descendants. A whole-object read or return keeps every field.
- Rebuild a private container only when dropping fields. Inputs that receive no writes can be left intact until
  a result is requested. Other references and lazy computations may keep the underlying data alive.

### 3.7 Plan files

- A plan written to YAML names every parameter, defaults included, so it runs the same after a default changes. A field
  parameter is written as its tuple paths, as lists, also where Python gave a field object.
- Writing a plan to YAML MUST refuse in-memory inputs, and refuses a default that YAML cannot hold.
- A plan file names its steps, so it reruns where they are registered: by an installed `annchain.steps` entry point,
  or by importing their module first. Checking refuses a step it cannot find, saying so.

> **Why:** a plan file with in-memory inputs could not run elsewhere.

### 3.8 Chains

- A chain is plans in order. A later plan reads an earlier plan's results by loading its targets (§3.4).
- When the chain is checked as a whole, a plan's input may be a path that an earlier plan's target will hold:
  - A load of that path sees the fields the target's write step reads. A read of anything else MUST be refused.
  - Where the write step reads an object whose fields under a prefix are known only once it runs (an object loaded
    from plain `InputPaths`, or a new output declared as a fielded class alone), a read under that prefix passes and
    is checked when the later plan runs. A write of `[obsm]` of such an object lets a later load read `[obsm, pca]`.
  - A path an earlier plan overwrites is taken to hold what that plan writes, not what it holds now.
  - A load of several paths, some existing and some written by an earlier plan, sees both: the pending fields as
    above, and what the path type's handler lists for the paths that exist.
  - When a write step has several targets or several fielded inputs, each of its targets is taken to hold every field
    the step reads. A later plan reading a field its target lacks then passes the chain's check, and is refused by its
    own check, which every plan runs on the real files before its first step.
- A single plan of a chain (`annchain chain --plan`) is checked alone, so its inputs MUST exist.
- A workflow engine that stages files elsewhere replaces a plan's inputs (`--input name=path`) and targets
  (`--target old=new`). The new paths are relative to the working directory, and `old` must be one of the plan's
  targets.

### 3.9 Reruns and failure

- Targets are written once, so a plan with a target that exists is refused before anything runs (§3.3, §6.1).
  Removing the target is how a user asks for a rerun.
- Whether a plan needs to run again is the workflow's to decide, not the engine's: run each plan as one workflow task
  (`annchain chain --plan`) and let the workflow skip tasks whose inputs and parameters did not change (Nextflow's
  `-resume`).
- A plan whose step fails raises. Targets its earlier steps wrote stay, and a rerun refuses them until they are
  removed. Earlier plans of the chain keep their targets. Cleaning up and retrying are the workflow engine's: a
  Nextflow task whose `--target` points into its work directory starts each retry in a fresh one.
- A chain is not rerun whole after one of its plans fails: the earlier plans' targets exist, so the check refuses it.
  Run the remaining plans one by one (`--plan`).
- Settings that do not change results (chunk sizes, thread counts) belong in dask's or anndata's configuration, not in
  step parameters.

> **Why:** a workflow sees a changed step parameter as a different task, and would rerun it.

## 4. Steps

For anyone who writes a step.

### 4.1 Declaring a step

```python
import anndata as ad

from annchain_core import step


@step(
    "example:add_pca",
    reads={"adata": ["use", "mask_obs"]},
    writes={"adata": ["out", ["varm", "{out[1]}"]]},
)
def add_pca(adata: ad.AnnData, *, use: tuple, out: tuple, n_comps: int = 50, mask_obs: tuple | None = None):
    """PCA of ``use`` fitted on the ``mask_obs`` rows: the projection into ``out``, the loadings into ``varm``."""
    ...  # the code that runs (§4.8)
```

- A step is a function declared with `@step`. Its body is the code that runs; there is no other.
- Its positional parameters are its **data inputs**. Each MUST be annotated with a type. A union is an unregistered
  type, so the step takes it whole. Annotations are evaluated when the step is first checked, so they may name classes
  imported later.
- Its keyword-only parameters are its **parameters**. Each parameter annotated `OutputPath` or `OutputPath | None` is a
  **target**, a path the step writes. A step MAY have several; `None` writes nothing.
- `step`, `inputs` and `outputs` are reserved, since a plan step uses them: a step with a parameter or data
  input of these names MUST be refused.
- Step names MUST be namespaced (`anndata:add_pca`).
- A step's name SHOULD say what kind of step it is: `add_*` only adds fields; a plain verb (`select`, `concat`, `load`,
  `write`) makes a new object or moves data in or out.

### 4.2 Fields

- A field is a non-empty tuple. There is no field for the whole value: `[]` as a field MUST be refused, and "every
  field" is `None` (§4.4) or `reads_all` (§4.3).
- A prefix holds every field under it: reading `("obsm",)` reads every `obsm` field, and MUST be refused when there is
  none.
- A field a step declares it writes or outputs may be a prefix: the planner lets a later read under it pass, and the
  run checks it.
- `FieldHandler` and `SameFieldsAs` are in `annchain_core.fields`.

### 4.3 Reads and writes

- `reads` and `writes` give, per fielded input, a list of the fields the step reads and adds.
- A fielded input not named in `reads` is read whole. So is one named in `reads_all`, whose fields named in `reads`
  must still be there.
- Each entry of such a list is one of:
  - a parameter name, which makes that parameter a field parameter (§4.4);
  - a template list, formatted with the bound parameters, such as `["varm", "{out[1]}"]`.
- Any other entry, a callable or a name that is no parameter included, MUST be refused when the step is declared:
  every field a step touches follows from a field parameter or a template. Naming an opaque input in `reads` or
  `writes` MUST be refused.

### 4.4 Field parameters

- A field parameter's value is parsed by the handler of its input's type (§5.2). The step gets the type's field
  objects; templates, `drop` and plan files use their tuple paths.
- A field parameter is annotated with its type's field classes (`field_types`, §5.2): one class, a union of them,
  either with `| None`, or `list[...]` of them. A type whose fields are tuple paths has no field classes; its field
  parameters are annotated `tuple`, `list[tuple]` or not at all.
- A parameter annotated with a fielded input's field classes is a field parameter, whether or not `reads` or `writes`
  names it, such as a load's `lazy`; so is one annotated `list[tuple]`. When the step's fielded inputs are of several
  types whose classes both fit, the step MUST name it in `reads` or `writes` instead.
- A field parameter annotated `list[...]` or `tuple[...]` holds several fields and arrives as a tuple of them. Any
  other, bare `list` and unannotated included, holds one field.
- What `None` and `[]` mean:
  - a single field parameter that is `None` names no field;
  - a list field parameter annotated `| None` that is `None` names every field, and `[]` names none;
  - one not annotated `| None` MUST refuse `None`;
  - a list parameter that is `None` MUST NOT name what a step writes.

### 4.5 New outputs

Declare a new object on the step with `@step(..., outputs={"model": Model})`. A plan step can rename it
with `outputs={"model": "fitted"}`. The plan exposes it to the caller with `returns={"fitted": None}`.

- Each entry in the step's `outputs` is one of:
  - a class. A fielded class alone has its fields known once the step runs, and they are not checked;
  - `(class, fields)`: a fielded class with exactly those fields, given as in `reads`;
  - `SameFieldsAs(input)`: a new object of the input's class with exactly the fields the step reads of that input;
  - `(class, SameFieldsAs(input))`: the same, of another class, such as a load's output from its path input.
- `SameFieldsAs(input, drop=param)` leaves out the fields a list field parameter (not `| None`) names, and those under
  them.
- The input `SameFieldsAs` names MUST have fields: of plain `InputPaths` or an opaque input, give the class alone. It
  MUST NOT name a collection.
- A new output MUST NOT be named like an input: a step adds fields to an input with `writes`.

### 4.6 Checking parameters

- `validate_params`, optional, takes as keywords the bound parameters it names (all of them with `**kwargs`), before
  templates are formatted, and raises on a bad combination. The planner reports whatever it raises as a problem of
  that step, before any data is read. A name that is not a parameter of the step MUST be refused when the step is
  declared.
- Parameters other than field parameters and targets are checked only by the step's `validate_params`.

### 4.7 Collections

- A data input annotated `dict[str, T]` is a collection: it takes several objects of type `T`, its members.
- A plan binds it to `{member: object}`, such as `inputs: {parts: {plate1: p1, plate2: p2}}`.
  The step gets a dict mapping each member name to its value.
- A field declared on a collection, such as `[obsm, pca]`, is that field of every member, and a write adds it to every
  member. A single member cannot be addressed.
- An error about a field names the member: `parts[plate1]`.
- Nothing is registered for a collection; there is no list form.

### 4.8 How a step is called

A decorated step is a declaration. Run it in a plan, including when it is the only step.
The engine calls its implementation as `fn(*inputs, **params)`: the inputs positionally, in the step’s order, then the bound parameters:
defaults filled in, field parameters parsed to fields (a field parameter holding several fields as a tuple), and each
`OutputPath` parameter as an `OutputPath` whose `path` is the target.

- A fielded input is a new value holding only the input's declared reads. An AnnData input holds the input's obs and
  var names and exactly those fields. The step MUST NOT add fields to it: it returns them.
- An opaque input is the value itself.

The declaration fixes the return shape for every call. For example, with `writes={"adata": ["out"]}` and
`outputs={"model": Model}`, return `({"out": values}, model)`, or `({}, model)` when `out=None`.

  | Declared on the step | Implementation returns                                  |
  | -------------------- | ------------------------------------------------------- |
  | Neither              | `None`                                                  |
  | Only `writes`        | The writes dict                                         |
  | Only `outputs`       | The single object, or a dict by output name for several |
  | Both                 | `(writes, outputs)` using the same forms as above       |

- For one written input, return `{key: value}`. For a collection, wrap these fields by member name.
  For several written inputs, wrap each result by input name. Include every written input and member,
  using `{}` for fields when a parameter selects none. For example,
  `{"cells": {"out": values}, "parts": {"a": {}, "b": {}}}`.
- A string matching a write parameter for that input names the single field it selects. Otherwise the handler
  parses the key as a field, such as `("varm", "pca")`. For a list parameter, return each field by path.
  A field under a declared prefix counts. Return each path only once.

The step borrows every selected field, even on a whole-object read. A handler MAY share or copy data (§5.2).
Neither choice gives the step permission to modify it.

### 4.9 Representations and conversions

- How an element is held (a NumPy array, a SciPy sparse matrix, a dask array, a backed handle on disk) is not part of
  its type or field, and annchain does not track it: the planner checks fields and parameters only.
- The engine itself converts no value and changes no chunking: a step gets each field as the type's handler selects
  it, a dask array or a backed handle included. The handler's `select` and `put` are the type's code and MAY convert
  an element on the way, as a copy or in another form (§5.2).
- A step that takes only some representations checks them at the start of its body and raises before it computes
  anything. A step that checks nothing takes its inputs in whatever form they have.
- A step that takes several representations of a field MUST handle each, and give the same result for each, within the
  tolerance it documents. For example, use the same solver for each: scanpy's PCA picks another default solver for
  dask input than for numpy.
- Conversion, rechunking included, belongs to a step. A step MAY convert its own input, or a plan MAY use a separate
  step, such as `anndata:add_materialized`, to read a lazy or backed field into memory once for several readers. See
  [checks](checks.md).
- A step SHOULD document the representations it takes or refuses and the dtypes it writes, and SHOULD NOT document its
  cost, such as loading a whole field or changing its sparse layout: that goes stale as the code changes.

### 4.10 What a step guarantees

A step:

1. MUST return exactly its declared writes and nothing else, add no field to an input itself, and return exactly its
   declared new outputs, each of its declared type with exactly its declared fields;
2. MUST NOT remove or replace an element it was given, or change obs or var names;
3. MUST NOT modify borrowed data in place, including nested objects and sparse matrix structure. A step MAY
   modify its own private working data. For example, copy a sparse matrix before sorting its indices;
4. MUST read only its inputs and parameters and write only its targets. It MUST NOT retain input references
   outside its returned results. Results MAY share storage or deferred computations with inputs. The same rules
   apply when deferred work runs, including to blocks received by a Dask task.

Even an intermediate field is borrowed at its last use. If a step returns X as a new layer, that layer may still
share the caller’s storage after the engine drops X.

For example, call an in-place Scanpy function on private working data. §6.2 describes enforcement.

### 4.11 Load and write steps

**Loading**

- A load step's input is a path type (§5.3), and its new output is `SameFieldsAs` that input.
- A path reaches a step as an `InputPaths`, or as the path type the step's input is annotated with: one path, or
  several read as one. The step opens it, so how it is opened is a step parameter.
- The load's parameters decide how each field is read: into memory, lazily, or backed. The engine chooses nothing.
- The planner does not know how a load holds what it makes; a reader that cannot take it raises when it runs (§4.9).
- A load step MAY read the elements its path type's handler lists to refuse a read the storage does not allow.
- A lazy reader MAY read its source more than once.

**Writing**

- A write step writes its target to the path it is given, in the format it documents; the engine MUST NOT convert
  elements on the way.
- A write step MUST NOT replace an existing path: it creates its target so that an existing one fails, for example with
  `os.mkdir` or `open(path, "x")`.
- Write steps run in plan order like any other step. A lazy field is computed when a write step writes it, so its
  sources MUST stay readable until then.

> **Why:** the engine checks each target again just before its step runs (§6.2), but only the write itself can close
> the gap between that check and the write.

### 4.12 Registering and finding steps

- A name is registered once per process: registering a step or a type under a name already registered MUST be refused,
  even by the same definition run again.
- A package exposes its steps through the `annchain.steps` entry point group, each entry point a module that registers
  steps.
- `annchain list` (`installed_steps()`) shows what is installed. `get_step(name)` finds a step, loading the group if the
  step is not registered yet.
- The `annchain` command is in the annchain package, not the engine, so it uses only the engine's public API:
  `annchain bind` prints `Step.bind(params)`, and `annchain check` prints what each step reads and writes, from
  `Chain.check()`.

## 5. Types

For anyone who adds a type, usually in a plugin.

### 5.1 Registering a type

- A type is what kind of object a data input is, by its Python class (`ad.AnnData`), named in the step's annotation. A
  step's declaration is written in types and fields.
- A type is registered with `register_type(cls, name=..., handler=...)`.
- `name` MUST be namespaced (`anndata:anndata`). A class MUST NOT be registered under two names, nor a name for two
  classes.
- A subclass of a registered class is of that type.
- A class registered without `handler`, or not registered at all, is opaque: it has no fields, and a step gets the
  value whole. `pandas.DataFrame`, for example, is opaque unless a package registers it with a handler.
- When an annotation is not registered, the `annchain.types` entry points are loaded once, so a package can register
  its types on import.

### 5.2 Field handlers

`handler` is an object with the `FieldHandler` protocol, from `annchain_core.fields`:

- `parse(f)`: a field object from the type's notation, such as a JSON list, or from a Python value that names a field.
  It raises on anything else.
- `fields(value)`: every field of `value` and its element, without loading data.
- `select(value, fields)`: select fields, including prefixes (`None` means every field). For a writable type,
  adding fields to the selection MUST leave the original object's fields unchanged. A selection MUST preserve
  the meaning of the selected data or fail. Handlers SHOULD guard against accidental changes to shared data.
- `put(value, field, element)`: add `element` to `value` as `field`.

By default the engine also uses `select` to build private containers and results. A handler MAY provide
`project(value, fields)` for this purpose under the same requirements. This lets a type preserve data in
a whole result even when it refuses whole-object reads by steps.

The engine holds fields as tuple paths, and the other methods take and give them. A handler whose field objects are not
tuple paths also has:

- `field_types`: a tuple of the classes its field objects are, which field parameters are annotated with (§4.4);
- `path(field)`: the field object as a tuple path.

`select` and `put` MAY convert an element; a type SHOULD document what they convert.

A `ReadOnlyFieldHandler` has all but `put`. A step MUST NOT write to a type registered with one, such as a path type.

The protocol does no I/O: loading and writing are steps.

### 5.3 Path types

- A path type is a subclass of `InputPaths` registered with a handler, such as the `annchain` package's `AnnDataPaths`.
- Its `fields(paths)` lists the fields the files hold, each element saying how the field is stored, from metadata
  only. It raises on files that cannot be read as one value: for AnnData, a store of another shape than its base, or a
  field in two stores.
- Its `select(paths, fields)` returns the paths, and raises on a read the files cannot give: for AnnData, a whole
  AnnData with `.raw`.
- Its handler is read-only, with no `put`.
- An input annotated with a path type takes plain `InputPaths`, as a plan file gives them, as that type.

### 5.4 Representations

How an element is held is not part of a type (§4.9). A plugin MAY name such representations and give its steps helpers
to check them.

## 6. Checks

What the planner checks before anything runs, and what the engine checks around each step. The rules a step or a
type declaration must follow, and what is refused when one is declared, are in §4 and §5.

### 6.1 Before a plan or chain runs

A plan MUST be checked in full before any of its steps runs, and a chain before any of its plans runs, from
declarations and store metadata; no element is read.

When the plan is checked, the planner lists the fields of the input paths that exist with their type’s handler, and
takes the fields of paths an earlier plan has yet to write from that plan (§3.8). A load of plain `InputPaths` has
fields unknown until it runs, and its readers are checked then.

The planner MUST refuse a plan in which, at least:

1. an input path does not exist and no earlier plan writes it; a path inside an earlier target counts as not
   existing;
2. a parameter is unknown or missing, or fails the step's `validate_params`, or a path type's handler raises;
3. a step input is unbound, bound to no object, or bound to an object of another type (such as a path bound to an
   AnnData input);
4. one object is bound to two inputs of a step, or one in-memory value of a fielded type is given as two plan inputs;
5. a step reads a field no input or earlier step provides (a load reading a field the files lack included);
6. a step writes a field that exists;
7. a new output takes a name in use, or two of a step's outputs take one name;
8. a target exists, is written twice in the chain, lies inside another target, or lies inside one of the plan's
   inputs;
9. `returns` names an object no input or step makes, fields of an opaque object or of paths, no fields, the empty
   field `[]`, or a field the object lacks once the plan ends.

A field of `returns` not known until the plan runs is checked right after the last step that makes or writes to the
object, before later steps write their targets.

- The planner SHOULD report every problem at once. It MAY stop at the first problem within one step's parameters.
- A step that cannot be bound is skipped, so later steps and `returns` MAY report problems that follow from it, such as
  a missing object.
- Checking raises `PlanError`, a `ValueError`.

### 6.2 Around each step

Before the call, the engine MUST check that each input is of its declared type, that every declared read exists and
that no declared write exists yet.

Just before a write step runs, the engine checks each of its targets again, and removes an `overwrite` target there.

After each call, the engine MUST check guarantees 1 and 2 of §4.10 (for 2, removed or replaced elements) on every input
and output, and refuse a violation with an error naming the step, before adding anything to the plan’s objects. A
field added in place, a duplicate or undeclared returned field, and a missing write are violations of 1.
The engine then adds the returned fields to the plan’s objects with the type’s `put`.

These guarantees assume conforming steps. The engine checks field changes. It cannot detect arbitrary mutations of
shared storage. A handler may block a write or isolate it in a copy. An unchecked mutation can affect later steps, the
caller or persistent data, even if the step fails. The engine cannot check retained references or deferred work.

## 7. Workflow engines (not normative)

annchain is not a workflow engine. It runs one plan, or the plans of a chain in order, in one process. It does not
schedule tasks, cache results, retry a failed task or resume a run. A workflow engine such as Nextflow does those, and
annchain runs inside it:

- **Check first.** `annchain check chain.yml` in the driver checks the whole chain before any task is submitted, from
  declarations and file metadata. A missing field, an unknown parameter or an existing target fails in seconds, not
  hours into a run.
- **One task per plan.** `annchain chain -f chain.yml --plan P` runs one plan, with `--input name=path` and
  `--target old=new` for staged files (§3.8). Each task checks its plan again on the files it is given. A step is
  never a task: a plan reads its data once and runs its steps in memory.
- **Caching and resume are the workflow's.** Targets are written once and never changed, so the workflow's default
  cache keys are safe without hashing large files, and its resume (Nextflow's `-resume`) skips plans whose inputs and
  parameters did not change (§3.9).

## Appendix A. Choices this draft makes

Each could reasonably go the other way.

- Data enters and leaves only through steps, so how a path is read or written is a checked parameter.
- The engine itself never changes dtype, sparse layout or chunking; steps and a type's handler may (§4.9).
- A step is one function, never chosen by what is installed or by what a load gives, so a chain runs the same code
  on every machine.
- annchain tracks fields, not how elements are held: a step checks what it is given, at plan time where the planner has
  the elements and always when it runs. A mismatch after a load is therefore found when the reader runs, not before
  the plan starts.

## Appendix B. Open

- **File-valued parameters** (a model folder, a gene-mapping table): declared, so the planner checks they exist and a
  workflow stages and caches them. Needed for `add_embedding`, which applies a model folder to write `[obsm, out]`.

- **Resource and environment labels** per plan (`gpu`, `env=concept`) for workflow engines.

- **Value checks before running**, such as `add_mask` values among a column's categories, read from the file.

- **Shape checks**: declared shapes (`n_comps`, widths of `use` and `out`).

- **Writers for opaque values** (a DataFrame, a model): today a project writes one with its own write step.

- **Loading a collection** from several stores in one step: collections come from Python or from steps today.

- **The separator of inline chains**: `then`; `!` (as in gst-launch and GDAL) needs quoting in shells.
