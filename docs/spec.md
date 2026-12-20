# annchain specification

Version 0.9, draft, December 2026.

This page describes how to [define a plan](#plan-inputs-and-steps), [request results](#what-a-plan-returns)
and [chain plans](#chains). The engine performs [planning checks](#planning-checks) before execution
and [runtime checks](#runtime-checks) around each step.

- Read the [step contract](spec/steps.md) for what a step declares, receives, may change and must return.
- See [types and field handlers](spec/types.md) for how the engine discovers, selects and adds fields.
- Look up [terms](#terms) shared by all three pages.

Across these pages, MUST, MUST NOT, SHOULD, SHOULD NOT and MAY have their RFC 2119 meanings.
Examples and notes marked **Why** are informative.

## Example

The [DataFrame example](new_type.md) registers columns as fields. This plan reads two columns,
computes their ratio and writes just the result.

```yaml
inputs: {counts: counts.zarr}
steps:
  - {step: "example:read_frame", inputs: {source: counts}, fields: [[hits], [total]]}
  - {step: "example:ratio", inputs: {frame: frame}, num: [hits], den: [total], out: [ratio]}
  - {step: "example:write_frame", inputs: {frame: frame}, target: ratio.zarr, fields: [[ratio]]}
```

The planner checks that `counts.zarr` has both columns and that `ratio.zarr` is available.
`example:ratio` returns the new column, and the engine adds it to `frame`. In a chain, a later plan
can declare a read of `ratio` before the first plan creates the file.

## Plan inputs and steps

- A plan consists of `inputs`, `steps` and optionally `returns`.
- In YAML, on the command line, and in a plan given as a dict (`Plan.from_dict`, a `Chain` of dicts), every input is a
  path, or a list of paths read as one `InputPaths`.
- `Plan(...)` in Python takes inputs as given. A file MUST be given as `InputPaths(...)`. A string is a string.
- A plan step names its `step`, binds each data input to an object (`inputs`), MAY rename the step's new outputs
  (`outputs`; by default they keep their own names), and gives the step's parameters.
- Relative paths of inputs and targets are relative to the plan file; in Python, to the plan's `folder`, by default the
  working directory when the plan is made. No other parameter is resolved as a path.
- Names are local to a plan. Each name identifies one object. A new output MUST NOT take a name in use.

## Storage and targets

- Data on disk MUST enter and leave a plan through [load and write steps](spec/steps.md#load-and-write-steps).
- A plan MUST NOT write to its inputs. It MAY write only its targets and create any missing parent directories.
- A target MUST be written only once. An existing target requires `overwrite`. Use
  `{path: ..., overwrite: true}` in YAML or `OutputPath(path, overwrite=True)` in Python.
  The engine removes it only when the writing step is about to run.

## What a plan returns

- `Plan.run()` always returns a dict, including for a single step or a single result. Without `returns` it returns `{}`.
- `returns` maps object names to the fields to keep, in result order. A name can refer to an input or a new output
  after renaming. For example, `returns: {frame: [[ratio]]}` keeps only the ratio column.
- `null` (`None` in Python) keeps the whole final value. Paths and opaque values take only `null`. A list keeps
  just the selected fields, including fields under a prefix. For a caller’s container, both forms
  return a separate container. Copy shared data before modifying it.
- A chain checks each plan’s `returns` and discards the results.

## Execution state and memory

- Writes belong to the run. Before adding fields to a caller’s container, the engine MUST make a private
  one, even if a step returned it under a new name. The caller’s fields stay unchanged on success and failure.
- After each step, drop finished objects from the run. Keep fields needed by later steps, overwrite checks or
  `returns`. A prefix keeps its descendants. A whole-object read or return keeps every field.
- Rebuild the run’s private container only when dropping fields. Each step gets its own [selection](spec/steps.md#how-a-step-is-called).
  Inputs that receive no writes can be left intact until a result is requested. Other references and lazy
  computations may keep the underlying data alive.

## Plan files

- A plan written to YAML lists all parameters with their defaults applied. Field parameters use tuple paths written as lists.
- Writing a plan to YAML MUST refuse in-memory inputs and defaults that YAML cannot represent.
- To rerun a plan file, [register its steps](spec/steps.md#registering-and-finding-steps). Checking reports any step it cannot find.

## Chains

Steps exchange objects in memory within a plan. Plans exchange data only through files. A later plan can load
an earlier plan’s target using a different [representation](spec/steps.md#representations-and-conversions).

When checking a chain, the planner infers what each pending target will contain.

- It uses the fields the writing step reads, before applying that step’s returned writes. This also applies
  to targets marked `overwrite`. The planner MUST refuse reads of fields known to be absent.
- For a load that combines several paths, it combines the inferred fields with those listed for existing files.
- If fields under a prefix are unknown until runtime, the planner defers checks under that prefix.
  This can happen with plain `InputPaths` or a new output declared by class alone.
- For several targets or fielded inputs, the planner assumes each target contains every field the step reads.
  Each plan checks the actual files before its first step, so a missing field can still fail at that point.

`Chain.check(only=name)` and `Chain.run(only=name)` check the named plan alone. Its input paths MUST exist.

## Planning checks

A plan MUST be checked in full before any of its steps runs, and a chain before any of its plans runs, from
declarations and store metadata; no element is read.

For existing files, the planner uses the [path handler](spec/types.md#path-types). For [pending targets](#chains),
it uses the earlier plan’s declarations. For plain `InputPaths`, the engine checks readers once the load runs.

The planner MUST refuse a plan in at least the following cases.

1. an input path does not exist and no earlier plan writes it; a path inside an earlier target counts as not
   existing;
2. a parameter is unknown, missing or rejected by `validate_params`, or a path handler raises;
3. a step input is unbound, names no object or has the wrong type (for example, passing the path `counts`
   directly to `ratio` instead of the loaded `frame`).
4. one object is bound to two inputs of a step, or the same container is given as two plan inputs;
5. a step reads a field no input or earlier step provides (a load reading a field the files lack included);
6. a step writes a field that exists;
7. a new output takes a name in use, or two of a step's outputs take one name;
8. a target exists without `overwrite`, is written twice in the chain, contains or lies inside another target,
   or overlaps one of the plan's input paths.
9. `returns` names an object no input or step makes, fields of an opaque object or of paths, no fields, the empty
   field `[]`, or a field the object lacks once the plan ends.

The planner SHOULD report every problem at once. It MAY stop at the first problem within one step’s parameters.
The planner skips steps it cannot bind. Later steps and `returns` MAY report resulting problems, such as
a missing object. Checking raises `PlanError`, a `ValueError`.

## Runtime checks

Before the call, the engine MUST check that each input is of its declared type, that every declared read exists and
that no declared write exists yet.

Just before a write step runs, the engine checks each target again and applies `overwrite`.

The engine rejects a handler that returns the source container itself. The handler is responsible for
isolating the [field bindings](spec/types.md#field-handlers).

Before applying writes with `put`, the engine MUST check the returned writes and outputs against the
[step contract](spec/steps.md#what-a-step-guarantees), including the use of distinct output containers.
It does not compare the step’s selection before and after the call.

A handler may block a mutation or isolate it in a copy. An unchecked mutation of borrowed data can
affect later steps, the caller or persistent storage, even if the step fails.

A field of `returns` not known until the plan runs is checked right after the last step that makes or writes to the
object, before later steps write their targets.

## Reruns and failure

- Each run checks inputs and targets again. The engine never resumes a partial run or reuses targets.
- If a step raises, execution stops and the error propagates. Earlier files and partial targets remain.
  The engine does not restore overwritten targets.

## Terms

**Data**

- **Type**: the Python class declared for a step input or new output, such as `pandas.DataFrame`.
- **Field**: a named part of an object. The plan uses the type’s notation, the engine uses a non-empty
  tuple path and the step receives the type’s field object. In the DataFrame example, `[hits]`
  in YAML becomes `("hits",)` in Python. The **element** at that field is the column itself.
- **Fielded type**: a type registered with a field handler, so it has fields. **Opaque type**: any other class; a step
  gets its values whole.
- **Field handler**: the object that parses, lists and selects the fields of a fielded type.
- **Path type**: an `InputPaths` subclass registered with a read-only field handler.
- **Object**: a value known in a plan by a name.
- **Container**: a fielded object, such as a DataFrame, excluding paths.
- **Collection**: a data input that takes several objects of one type, its **members**.

**Steps**

- **Step**: a function registered with `@step`.
- **Data input**: a positional parameter of a step. **Parameter**: a keyword-only parameter.
- **Field parameter**: a parameter whose value names fields.
- **Target**: a path a step writes, given as an `OutputPath` parameter.
- **New output**: an object a step makes and returns, as opposed to fields it adds to an input.
- **Load step**: a step whose data inputs are all paths (`InputPaths` or a path type) and that makes one new output.
  **Write step**: a step with an `OutputPath` parameter.
- **Bound parameters**: the values passed to a step after applying defaults, parsing fields and resolving
  target paths. The engine checks the step’s declarations when it binds the step.

**Plans**

- **Plan**: inputs and steps, run in memory in one process.
- **In-memory input**: a plan input supplied as a Python value other than paths.
- **Intermediate**: a field or object a plan makes that it neither returns nor writes to a target.
- **Chain**: an ordered sequence of plans.
- **Engine**: the code that checks and runs plans.
  **Planner**: the code that checks a plan or chain before anything runs.
