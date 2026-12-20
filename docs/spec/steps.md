# Step contract

## Declaring a step

```python
import pandas as pd

from annchain_core import step


@step("example:ratio", reads={"frame": ["num", "den"]}, writes={"frame": ["out"]})
def ratio(frame: pd.DataFrame, *, num: tuple, den: tuple, out: tuple):
    return {"out": frame[num[0]] / frame[den[0]]}
```

- Step names MUST include a namespace, as in `example:ratio`. Positional parameters are data inputs.
  Keyword-only parameters configure the step. The names `step`, `inputs` and `outputs` are reserved and MUST be rejected.
- Each input MUST have a type annotation, evaluated at first check. A union is opaque.
- A parameter annotated `OutputPath` or `OutputPath | None` is a target. A step MAY have several.
  A target set to `None` writes nothing.

## Fields

- The empty field `[]` MUST be refused. A prefix selects all fields beginning with that path.
- A read MUST match at least one field. For a declared write or output prefix, the engine checks
  reads beneath that prefix at runtime.

## Reads and writes

- `reads` and `writes` list the fields read and added per input. The declaration MUST reject opaque
  inputs in either list.
- Inputs omitted from `reads` or named in `reads_all` are read whole. Explicit reads still have to exist.
- Each entry MUST be a parameter name or a template list formatted with the bound parameters.
  For example, `["{out[0]}_count"]` gives `[ratio_count]` when `out` is `[ratio]`.
  The declaration MUST reject unknown names and other entries.

## Field parameters

- Naming a parameter in `reads` or `writes` makes it a field parameter. The input’s handler parses it.
  Templates, `drop` and plan files use tuple paths.
- Annotations using an input’s [field classes](types.md#field-handlers) or `list[tuple]` also identify
  field parameters. If several input types match, `reads` or `writes` MUST identify the input.
- A field annotation can be a field class, a union of field classes or a list of them, optionally with
  `| None`. Tuple-path handlers accept `tuple`, `list[tuple]` or no annotation.
- `list[...]` and `tuple[...]` pass several fields as a tuple. Other annotations, including bare `list`,
  and unannotated parameters pass one field.
- For a single field, `None` selects nothing. For a list, `[]` selects nothing and `None` selects all fields.
  A list parameter MUST reject `None` unless annotated with `| None`. A list set to `None` MUST NOT name writes.

## New outputs

Each `outputs` entry declares one of the following.

- A class alone leaves the fields unspecified until runtime.
- `(class, fields)` declares exactly the listed fields, using the notation of `reads`.
- `SameFieldsAs(input)` uses the input’s class and the fields read from it.
- `(class, SameFieldsAs(input))` uses those fields with a different class.

`SameFieldsAs` MUST name one fielded input and MUST NOT name a collection.
Its optional `drop` names a non-nullable list field parameter. It excludes those fields and their
descendants. For plain `InputPaths` or an opaque input, give
the output class alone. An output MUST NOT reuse an input name.

## Checking parameters

- Before formatting templates, the planner calls the optional `validate_params` with the bound parameters
  it names, or all parameters for `**kwargs`. It reports any exception against the step.
  The declaration MUST reject names that are not step parameters.
- Only `validate_params` checks parameters other than fields and targets.

## Collections

An input annotated `dict[str, T]` takes a collection of objects of type `T` without separate registration.
Bind it as `inputs: {parts: {a: first_frame, b: second_frame}}`. The step gets a dict keyed by member
name. Reads and writes apply to every member. Errors identify the member, for example `parts[a]`.
Individual member declarations and list bindings are unsupported.

## How a step is called

A decorated step is a declaration. Run it in a plan, including when it is the only step.
The engine calls `fn(*inputs, **params)` with inputs in declaration order and bound parameters by name.
Each target is an `OutputPath`.

- For a [container](../spec.md#terms), the handler supplies a private selection holding only the declared reads.
- A [path type](types.md#path-types) supplies the paths.
- An opaque input is the value itself.

## Return values

The declaration fixes the return shape even when optional writes are absent.

  | Declared on the step | Implementation returns                                  |
  | -------------------- | ------------------------------------------------------- |
  | Neither              | `None`                                                  |
  | Only `writes`        | The writes dict                                         |
  | Only `outputs`       | The single object, or a dict by output name for several |
  | Both                 | `(writes, outputs)` using the same forms as above       |

- For one written input, return `{key: value}`. For several, wrap each dict by input name.
  For a collection, wrap each member’s writes by member name. Include every written input and member,
  using `{}` when no fields are selected.
- A write parameter’s name identifies its single selected field. Otherwise the handler parses the key.
  For a list parameter, return each field by path. Each path MUST appear once and may fall under a declared prefix.
- A step MAY add, remove or replace fields in its private selection. Only returned writes and outputs
  reach the plan. The step MAY return the edited selection as a declared output.

## Representations and conversions

- A field can hold data in memory, a deferred computation or a handle to external storage. The planner
  does not track this representation as part of the type or field.
- The engine passes values through without converting or rechunking them. Steps MAY convert data.
  Handlers MAY convert elements when selecting or adding fields.
- A step that accepts only some representations checks its inputs before computing and raises on any
  unsupported representation. A step that checks nothing accepts all representations.
- A step that accepts several representations MUST give the same result for each, within its documented tolerance.

## What a step guarantees

1. A step MUST return exactly its declared writes and outputs with the declared types and fields.
   Two outputs MUST NOT share a container. Their elements MAY share storage.
2. All selected data is borrowed, including metadata and nested values. A step MUST NOT mutate it
   or modify opaque inputs. It MAY modify private working data.
3. A step MUST read only declared inputs and parameters and write only declared targets.
4. A step MUST NOT retain input references outside its results. Results MAY share storage or deferred
   computations with inputs.

These rules also apply to deferred work.

## Load and write steps

- A load step takes only paths and produces one output. For a [path type](types.md#path-types),
  it declares that output with `SameFieldsAs`. Its parameters determine how it reads each field.
  It MAY inspect metadata to refuse unsupported reads. Lazy readers MAY read a source repeatedly.
- A write step has an `OutputPath` parameter. It MUST create its target in the documented format and
  fail if the path already exists.
- Write steps run in plan order. Sources of lazy fields MUST remain readable until the write computes them.

## Registering and finding steps

- A step name MUST be registered only once per process, even for the same definition.
- A package exposes its steps through the `annchain.steps` entry point group, each entry point a module that registers
  steps.
