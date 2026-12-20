# annchain specification

Version 0.9, draft, December 2026.

This specification defines how `annchain-core` checks and runs plans and what it requires of steps and field
handlers.

MUST, MUST NOT, SHOULD, SHOULD NOT and MAY have their RFC 2119 meanings. The overview, examples and notes
marked **Why** are informative.

## 1. Overview

The [DataFrame example](new_type.md) registers columns as fields. This plan reads two columns,
computes their ratio and writes just the result.

```yaml
inputs: {counts: counts.zarr}
steps:
  - {step: "example:read_frame", inputs: {source: counts}, fields: [[hits], [total]]}
  - {step: "example:ratio", inputs: {frame: frame}, num: [hits], den: [total], out: [ratio]}
  - {step: "example:write_frame", inputs: {frame: frame}, target: ratio.zarr, fields: [[ratio]]}
```

- `example:read_frame` loads `hits` and `total` from `counts.zarr` into a DataFrame named `frame`.
- `example:ratio` returns the new column. The engine adds it to `frame` as `ratio`.
- `example:write_frame` writes `ratio` to the target `ratio.zarr`.

Before running, the planner checks that the source has both columns, that the steps can read the fields
they need and that the target is available. In a chain, a later plan can declare a read of `ratio`
before the first plan creates the file (§3.8).

What annchain guarantees, in short:

1. A plan, or a chain, is checked as a whole before anything runs, from declarations and file metadata (§6).
2. A step borrows the fields it declares it reads (§4.8) and leaves them unchanged (§4.10).
3. A step returns its declared writes. The engine checks and applies them (§6.2).
4. Files enter through loads and leave through writes (§3.3). In memory, a plan leaves its inputs unchanged and
   exposes results through `returns` (§3.5–3.6).
5. The engine itself converts no data: conversion is done by steps, and by the type's handler where it selects or puts
   fields (§4.9).

## 2. Terms

Each term is defined here once; the section in brackets holds its rules.

**Data**

- **Type**: the Python class declared for a step input or new output, such as `pandas.DataFrame` (§5).
- **Field**: a named part of an object. The plan uses the type’s notation (§5.2), the engine uses a non-empty
  tuple path (§4.2) and the step receives the type’s field object (§4.4). In the DataFrame example, `[hits]`
  in YAML becomes `("hits",)` in Python. The **element** at that field is the column itself.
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

- Load and write steps handle storage formats. Data on disk MUST enter a plan only through load steps and
  leave it only through write steps (§4.11).
- A plan MUST write nothing but its targets, and the missing parent folders of its targets. Intermediates are not
  written.
- A plan MUST NOT write to its inputs.
- A target MUST NOT exist when the plan is checked, unless it is marked `overwrite`: `{path: ..., overwrite: true}` in
  YAML, `OutputPath(path, overwrite=True)` in Python. The engine then removes what is there just before the step that
  writes it runs, never earlier, so a plan that fails before that step leaves it as it was.
- Every other target is written once and never changed.

### 3.4 Where data passes

Steps in a plan exchange objects in memory (§4.8). A load step determines how each field is held (§4.11).
Plans in a chain exchange data through files. A later plan loads an earlier plan’s targets. The representation
returned by the load can differ from the one written (§4.9).

### 3.5 What a plan returns

- `Plan.run()` always returns a dict, including for a single step or a single result. Without `returns` it returns `{}`.
- `returns` maps object names to the fields to keep, in result order. A name can refer to an input or a new output
  after renaming. For example, `returns: {frame: [[ratio]]}` keeps only the ratio column.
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
  - A load of that path sees the fields the target's write step reads, before the engine applies any
    in-memory writes returned by the same step. A read of anything else MUST be refused.
  - Where the write step reads an object whose fields under a prefix are known only once it runs (an object loaded
    from plain `InputPaths`, or a new output declared as a fielded class alone), a read under that prefix passes and
    is checked when the later plan runs.
  - A path an earlier plan overwrites is taken to hold what that plan writes, not what it holds now.
  - A load of several paths, some existing and some written by an earlier plan, sees both: the pending fields as
    above, and what the path type's handler lists for the paths that exist.
  - When a write step has several targets or several fielded inputs, each of its targets is taken to hold every field
    the step reads. A later plan reading a field its target lacks then passes the chain's check, and is refused by its
    own check, which every plan runs on the real files before its first step.
- `Chain.check(only=name)` and `Chain.run(only=name)` check the named plan alone. Its input paths MUST exist.

### 3.9 Reruns and failure

- Each run checks its inputs and targets again. The engine does not reuse existing targets or resume a partial run.
- If a step raises, execution stops and the error propagates. Files written by earlier steps or plans remain.
  The engine does not clean up partial targets or restore an overwritten target.
- The same target rules apply on a rerun (§3.3). An existing target prevents the run unless marked `overwrite`.

## 4. Steps

For anyone who writes a step.

### 4.1 Declaring a step

```python
import pandas as pd

from annchain_core import step


@step("example:ratio", reads={"frame": ["num", "den"]}, writes={"frame": ["out"]})
def ratio(frame: pd.DataFrame, *, num: tuple, den: tuple, out: tuple):
    return {"out": frame[num[0]] / frame[den[0]]}
```

- A step is a function declared with `@step`. Its body is the code that runs; there is no other.
- Its positional parameters are its **data inputs**. Each MUST be annotated with a type. A union is an unregistered
  type, so the step takes it whole. Annotations are evaluated when the step is first checked, so they may name classes
  imported later.
- Its keyword-only parameters are its **parameters**. Each parameter annotated `OutputPath` or `OutputPath | None` is a
  **target**, a path the step writes. A step MAY have several; `None` writes nothing.
- `step`, `inputs` and `outputs` are reserved, since a plan step uses them: a step with a parameter or data
  input of these names MUST be refused.
- Step names MUST be namespaced (`example:ratio`).

### 4.2 Fields

- A field is a non-empty tuple. There is no field for the whole value: `[]` as a field MUST be refused, and "every
  field" is `None` (§4.4) or `reads_all` (§4.3).
- A prefix selects every field whose path begins with it. A read MUST be refused if no field matches.
  The DataFrame example uses one-part paths, so each read by path selects one column.
- A field a step declares it writes or outputs may be a prefix: the planner lets a later read under it pass, and the
  run checks it.
- `FieldHandler` and `SameFieldsAs` are in `annchain_core.fields`.

### 4.3 Reads and writes

- `reads` and `writes` give, per fielded input, a list of the fields the step reads and adds.
- A fielded input not named in `reads` is read whole. So is one named in `reads_all`, whose fields named in `reads`
  must still be there.
- Each entry of such a list is one of:
  - a parameter name, which makes that parameter a field parameter (§4.4);
  - a template list formatted with the bound parameters. For example, `["{out[0]}_count"]` gives `[ratio_count]`
    when `out` is `[ratio]`.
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
  names it. So is one annotated `list[tuple]`. When the step's fielded inputs are of several
  types whose classes both fit, the step MUST name it in `reads` or `writes` instead.
- A field parameter annotated `list[...]` or `tuple[...]` holds several fields and arrives as a tuple of them. Any
  other, bare `list` and unannotated included, holds one field.
- What `None` and `[]` mean:
  - a single field parameter that is `None` names no field;
  - a list field parameter annotated `| None` that is `None` names every field, and `[]` names none;
  - one not annotated `| None` MUST refuse `None`;
  - a list parameter that is `None` MUST NOT name what a step writes.

### 4.5 New outputs

The load in §1 declares `outputs={"frame": (pd.DataFrame, SameFieldsAs("source"))}`. A plan step can
rename that output with `outputs={"frame": "counts_frame"}`. Later steps and `returns` use the new name.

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
- A plan binds it to `{member: object}`, such as `inputs: {parts: {a: first_frame, b: second_frame}}`.
  The step gets a dict mapping each member name to its value.
- A field declared on a collection, such as `[hits]`, is that field of every member, and a write adds it to every
  member. A single member cannot be addressed.
- An error about a field names the member: `parts[a]`.
- Nothing is registered for a collection; there is no list form.

### 4.8 How a step is called

A decorated step is a declaration. Run it in a plan, including when it is the only step.
The engine calls the implementation as `fn(*inputs, **params)`. It passes inputs in declaration order and
bound parameters by name. It fills in defaults, parses field parameters (§4.4) and supplies each target
as an `OutputPath`.

- For a fielded object, the handler supplies a new container holding only the declared reads (§5.2).
  Path types follow §5.3.
- An opaque input is the value itself.

The declaration fixes the return shape for every call. In §1, `read_frame` returns a DataFrame,
`ratio` returns a dict of writes and `write_frame` returns `None`.

  | Declared on the step | Implementation returns                                  |
  | -------------------- | ------------------------------------------------------- |
  | Neither              | `None`                                                  |
  | Only `writes`        | The writes dict                                         |
  | Only `outputs`       | The single object, or a dict by output name for several |
  | Both                 | `(writes, outputs)` using the same forms as above       |

- A step declaring both `writes={"frame": ["out"]}` and `outputs={"summary": float}` returns
  `({"out": column}, summary)`. If `out` is optional and set to `None`, it still returns `({}, summary)`.
- For one written input, return `{key: value}`. For a collection, wrap these fields by member name.
  For several written inputs, wrap each result by input name. Include every written input and member,
  using `{}` for fields when a parameter selects none. For example,
  `{"frame": {"out": column}, "parts": {"a": {}, "b": {}}}`.
- A string matching a write parameter for that input names the single field it selects. Otherwise the handler
  parses the key as a field, such as `("ratio",)`. For a list parameter, return each field by path.
  A field under a declared prefix counts. Return each path only once.

The step borrows every selected field, even on a whole-object read. A handler MAY share or copy data (§5.2).
Neither choice gives the step permission to modify it.

### 4.9 Representations and conversions

- A field can hold data in memory, a deferred computation or a handle to external storage. The planner
  does not track this representation as part of the type or field.
- The engine passes values through without converting or rechunking them. A handler MAY convert an element
  when selecting or adding a field (§5.2). A step MAY convert data itself or use the result of a separate
  conversion step.
- A step that accepts only some representations checks its inputs before computing and raises on any
  unsupported representation. A step that checks nothing accepts all representations.
- A step that accepts several representations MUST give the same result for each, within its documented tolerance.
- A step SHOULD document which representations it accepts and the dtypes it writes. It SHOULD NOT promise
  a particular conversion cost.

### 4.10 What a step guarantees

1. A step MUST return exactly its declared writes and new outputs. Each new output MUST have its declared type
   and fields. The step MUST NOT add fields to an input itself.
2. A step MUST NOT remove or replace an input element or change the input’s structure or metadata.
3. A step MUST NOT modify borrowed data in place, including nested objects. It MAY modify private working data.
4. A step MUST read only its inputs and parameters and write only its targets. It MUST NOT retain input references
   outside its returned results. Results MAY share storage or deferred computations with inputs. The same rules
   apply to inputs received by deferred computations.

Even an intermediate field is borrowed at its last use. Returning a column under a new name can leave both
columns sharing storage. Dropping the original field does not give a later step permission to modify the data.

See §6.2 for the checks the engine can enforce.

### 4.11 Load and write steps

**Loading**

- A load step's input is a path type (§5.3), and its new output is `SameFieldsAs` that input.
- A path reaches a step as an `InputPaths`, or as the path type the step's input is annotated with: one path, or
  several read as one. The step opens it, so how it is opened is a step parameter.
- The load's parameters decide how each field is read: into memory, lazily, or backed. The engine chooses nothing.
- The planner does not know how a load holds what it makes; a reader that cannot take it raises when it runs (§4.9).
- A load step MAY inspect storage metadata to refuse an unsupported read.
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
- `installed_steps()` lists installed steps. `get_step(name)` finds a step, loading the group if the step is
  not registered yet.

## 5. Types

For anyone who adds a type, usually in a plugin.

### 5.1 Registering a type

- Register a type with `register_type(cls, name=..., handler=...)`. The example registers `pd.DataFrame`
  as `example:frame` with a handler for columns.
- A name MUST be namespaced. A class MUST NOT be registered under two names, nor a name for two classes.
- A subclass of a registered class is of that type.
- A class registered without `handler`, or not registered at all, is opaque: it has no fields, and a step gets the
  value whole.
- When an annotation is not registered, the `annchain.types` entry points are loaded once, so a package can register
  its types on import.

### 5.2 Field handlers

`handler` is an object with the `FieldHandler` protocol, from `annchain_core.fields`:

- `parse(f)`: a field object from the type's notation, such as a JSON list, or from a Python value that names a field.
  It raises on anything else.
- `fields(value)` lists field paths without fetching elements. The engine uses those paths for planning,
  output checks and field release.
- `get(value, field)` returns one element without copying or computing it. In-memory handlers MUST provide
  it, including read-only handlers. The engine uses it only on a step’s selected inputs to check for
  replacements before and after the call.
- `select(value, fields)`: select fields, including prefixes (`None` means every field). For a writable type,
  adding fields to the selection MUST leave the original object's fields unchanged. A selection MUST preserve
  the meaning of the selected data or fail. Handlers SHOULD guard against accidental changes to shared data.
- `put(value, field, element)`: add `element` to `value` as `field`.

A handler MAY supply any of these methods independently.

- `same_element(old, new)` decides whether two different Python objects represent the same element. By default
  only object identity counts. For example, a DataFrame handler can compare columns that pandas wraps afresh.
- `check_selection(value, fields)` can refuse an unsupported selection on an in-memory plan input during
  planning, without constructing it. It sees the original input, so it MUST allow fields that earlier steps
  will add. The engine checks field availability separately. `select` MUST enforce the restriction at runtime.

By default the engine also uses `select` to build private containers and results. A handler MAY provide
`project(value, fields)` for this purpose under the same requirements. This lets a type preserve data in
a whole result even when it refuses whole-object reads by steps.

The engine holds fields as tuple paths, and the other methods take and give them. A handler whose field objects are not
tuple paths also has:

- `field_types`: a tuple of the classes its field objects are, which field parameters are annotated with (§4.4);
- `path(field)`: the field object as a tuple path.

`select` and `put` MAY convert an element; a type SHOULD document what they convert.

A read-only handler omits `put`. A step MUST NOT write to a type registered with one.

Handlers MAY inspect metadata. Steps load and write data.

### 5.3 Path types

- A path type is a subclass of `InputPaths` registered with a read-only handler. The engine converts plain
  `InputPaths` to the path type declared by the step.
- `fields(paths)` lists field paths from metadata alone and raises if the paths cannot be read as one value.
  Path handlers need neither `get` nor `put`. Storage details stay with the plugin. In §1 the handler for
  `FramePaths` lists the columns of `counts.zarr`.
- `select(paths, fields)` returns the paths and raises if the requested read is unsupported.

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
2. a parameter is unknown, missing or rejected by `validate_params`, a path handler raises, or a handler
   refuses a selection during planning;
3. a step input is unbound, names no object or has the wrong type (for example, passing the path `counts`
   directly to `ratio` instead of the loaded `frame`).
4. one object is bound to two inputs of a step, or one in-memory value of a fielded type is given as two plan inputs;
5. a step reads a field no input or earlier step provides (a load reading a field the files lack included);
6. a step writes a field that exists;
7. a new output takes a name in use, or two of a step's outputs take one name;
8. a target exists without `overwrite`, is written twice in the chain, contains or lies inside another target,
   or overlaps one of the plan's input paths (§3.3).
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
