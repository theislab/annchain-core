# annchain specification

Version 0.10, draft, December 2026.

This page defines plans, chains and execution. See also the [step contract](spec/steps.md),
[types and field handlers](spec/types.md) and [shared terms](#terms).

MUST, MUST NOT, SHOULD, SHOULD NOT and MAY have their RFC 2119 meanings. Examples are informative.

## Example

This plan uses the [DataFrame steps](new_type.md).

```yaml
inputs: {counts: counts.zarr}
steps:
  - {step: "example:read_frame", inputs: {source: counts}, fields: [[hits], [total]]}
  - {step: "example:ratio", inputs: {frame: frame}, num: [hits], den: [total], out: [ratio]}
  - {step: "example:write_frame", inputs: {frame: frame}, target: ratio.zarr, fields: [[ratio]]}
```

## Plan inputs and steps

- A plan runs in one process. It consists of `inputs`, `steps` and optionally `returns`.
- In YAML, on the command line and in dict plans (`Plan.from_dict` or a `Chain` of dicts), each input
  is a path or a list of paths treated as one `InputPaths`.
- `Plan(...)` takes Python values as given. Files MUST be supplied as `InputPaths(...)`.
- Each step names its `step`, binds `inputs` to named objects and supplies parameters. It MAY rename
  new outputs through `outputs`. Otherwise they retain their declared names.
- Names are local to the plan and identify one object each.
- Only input and target paths are resolved relative to the plan file or, in Python, the plan’s `folder`.
  The default folder is the working directory at plan creation.

## Storage and targets

- Data on disk MUST enter and leave a plan through [load and write steps](spec/steps.md#load-and-write-steps).
- A plan MUST NOT write to its inputs. It MAY write only its targets and create any missing parent directories.
- Each target MUST be written only once. To replace an existing target, use
  `{path: ..., overwrite: true}` in YAML or `OutputPath(path, overwrite=True)` in Python.

## What a plan returns

- `returns` maps object names to field selections. Use the final names of inputs and outputs after renaming.
- `Plan.run()` returns a dict in that order, or `{}` when `returns` is omitted.
- `null` (`None` in Python) keeps the whole value. A list keeps the selected fields, including descendants
  of prefixes. Paths and opaque values accept only `null`.
- A returned container is separate from the caller’s container. They MAY share element storage.
- A chain checks each plan’s `returns` and discards the results.

## Execution state and memory

The engine MUST leave caller-provided containers unchanged on success and failure, even under a new
output name. After each step it releases objects and fields no longer needed for later reads, overwrite
checks or `returns`. A prefix retains its descendants. A whole-object read or return retains all fields.

## Plan files

- YAML serialization includes defaults and writes field paths as lists. It MUST reject non-path inputs
  and defaults that YAML cannot represent.
- Checking MUST report any [unregistered step](spec/steps.md#registering-and-finding-steps).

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

A chain MUST use the same bound steps and resolved targets throughout a run. Each plan checks the
actual input files before its first step, so a missing field can still fail at that point.

`Chain.check(only=name)` and `Chain.run(only=name)` check the named plan alone. Its input paths MUST exist.

## Planning checks

The planner MUST check the whole plan or chain before execution, using declarations and metadata
without reading elements. It uses [path handlers](spec/types.md#path-types) for existing files and
[chain inference](#chains) for pending targets. Reads from plain `InputPaths` are checked once loaded.

The planner MUST reject the following cases.

1. An input path is missing and no earlier plan produces it. A path inside an earlier target counts as missing.
2. A parameter is unknown, missing or rejected by `validate_params`, or a path handler raises.
3. A step input is unbound or refers to a missing object or one of the wrong type.
4. Two inputs of a step name the same object, or two plan inputs share a container.
5. A step reads an unavailable field or writes an existing one.
6. An output name is already in use or assigned twice.
7. A target exists without `overwrite`, is written twice in a chain, overlaps another target or overlaps
   a plan input path.
8. `returns` names a missing object, selects fields of paths or opaque values, specifies an empty list
   or field, or requests a field absent at the end of the plan.

Checking raises `PlanError`, a `ValueError`. The planner SHOULD report all problems together. It MAY stop
at the first parameter error per step. It skips steps it cannot bind, which can cause further errors.

## Optional preflight

`check` and `run` accept a synchronous `preflight(plan, steps)` callback. After all planning checks pass, the engine
calls it once per selected plan, in order, before executing any step. It receives the plan and its bound
steps and MUST leave both and their inputs unchanged. Raising `PlanError` rejects the plan.

The callback receives Python values. After preflight, `check()` serializes its result and can fail on
parameters that have no plan-file representation. `run()` passes them through without serialization.

## Runtime checks

- Before each call, the engine MUST check input types, the presence of declared reads and the absence
  of declared writes. It rejects a handler that returns the source container itself.
- The engine rechecks targets and removes those marked `overwrite` only immediately before the write step.
- Before applying writes with `put`, the engine MUST validate returned writes, output names, types,
  declared fields and distinct output containers against the [step contract](spec/steps.md#what-a-step-guarantees).
- If a requested result’s fields are unknown at planning time, the engine checks them immediately
  after the last step that creates or writes to that object.

## Reruns and failure

- Each run checks inputs and targets again. The engine never resumes a partial run or reuses targets.
- If a step raises, execution stops and the error propagates. Earlier files and partial targets remain.
  The engine does not restore overwritten targets.

## Terms

- A **field** names part of an object. Its **element** is the value at that field. The engine uses
  non-empty tuple paths. A step receives the field objects supplied by the type’s handler.
- A **fielded type** has a registered field handler. Other types are **opaque**.
- A **container** is a fielded object other than a path.
- **Bound parameters** have defaults applied, field references parsed and target paths resolved.
  The engine checks the step’s declarations when it binds the step.
