# Step contract

A [plan](../spec.md#example) binds objects to the inputs of a registered step. The declaration tells
the planner what the step reads and produces. The [implementation](#how-a-step-is-called) computes
and [returns](#return-values) the results.

## Declaring a step

```python
import pandas as pd

from annchain_core import step


@step("example:ratio", reads={"frame": ["num", "den"]}, writes={"frame": ["out"]})
def ratio(frame: pd.DataFrame, *, num: tuple, den: tuple, out: tuple):
    return {"out": frame[num[0]] / frame[den[0]]}
```

- Positional parameters are data inputs. Keyword-only parameters configure the step.
- Each data input MUST have a type annotation. A union is opaque. Annotations are evaluated when the step is
  first checked, so they may name classes imported later.
- A parameter annotated `OutputPath` or `OutputPath | None` is a target. A step MAY have several.
  A target set to `None` writes nothing.
- `step`, `inputs` and `outputs` are reserved, since a plan step uses them: a step with a parameter or data
  input of these names MUST be refused.
- Step names MUST be namespaced (`example:ratio`).

## Fields

A field names part of an object. The engine uses tuple paths and the step receives the field objects
provided by its [handler](types.md#field-handlers).

- The empty field `[]` MUST be refused. To select all fields, use `None` or `reads_all`.
- A prefix selects every field whose path begins with it. A read MUST be refused if no field matches.
  The DataFrame example uses one-part paths, so each read by path selects one column.
- A field a step declares it writes or outputs may be a prefix: the planner lets a later read under it pass, and the
  run checks it.
- `FieldHandler` and `SameFieldsAs` are in `annchain_core.fields`.

## Reads and writes

- `reads` and `writes` give, per fielded input, a list of the fields the step reads and adds.
- A fielded input not named in `reads` is read whole. So is one named in `reads_all`, whose fields named in `reads`
  must still be there.
- Each entry of such a list is one of:
  - a parameter name, which makes that parameter a field parameter;
  - a template list formatted with the bound parameters. For example, `["{out[0]}_count"]` gives `[ratio_count]`
    when `out` is `[ratio]`.
- The declaration MUST reject any other entry, including a callable or an unknown parameter name.
  It MUST also reject opaque inputs in `reads` or `writes`.

## Field parameters

- The handler parses each field parameter. Templates, `drop` and plan files use the corresponding tuple paths.
- A field parameter is annotated with its type's field classes ([`field_types`](types.md#field-handlers)): one class, a union of them,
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

## New outputs

The load in the [example plan](../spec.md#example) declares
`outputs={"frame": (pd.DataFrame, SameFieldsAs("source"))}`. A plan step can rename that output with
`outputs={"frame": "counts_frame"}`. Later steps and `returns` use the new name.

- Each entry in the step's `outputs` is one of:
  - a class. A fielded class alone has its fields known once the step runs, and they are not checked;
  - `(class, fields)`: a fielded class with exactly those fields, given as in `reads`;
  - `SameFieldsAs(input)`: a new object of the input's class with exactly the fields the step reads of that input;
  - `(class, SameFieldsAs(input))`: the same, of another class, such as a load's output from its path input.
- `SameFieldsAs(input, drop=param)` leaves out the fields a list field parameter (not `| None`) names, and those under
  them.
- `SameFieldsAs` MUST name one fielded input. Collections are excluded. For plain `InputPaths` or an opaque
  input, give the output class alone.
- A new output MUST NOT be named like an input: a step adds fields to an input with `writes`.

## Checking parameters

- Before formatting templates, the planner calls the optional `validate_params` with the bound parameters
  it names, or all parameters for `**kwargs`. It reports any exception against the step.
  The declaration MUST reject names that are not step parameters.
- Only `validate_params` checks parameters other than fields and targets.

## Collections

- An input annotated `dict[str, T]` takes a collection of objects of type `T`. A plan binds it with
  `inputs: {parts: {a: first_frame, b: second_frame}}`. The step gets a dict of values keyed by member name.
- A field declared on a collection, such as `[hits]`, is that field of every member, and a write adds it to every
  member. A single member cannot be addressed.
- An error about a field names the member: `parts[a]`.
- Nothing is registered for a collection; there is no list form.

## How a step is called

A decorated step is a declaration. Run it in a plan, including when it is the only step.
The engine calls `fn(*inputs, **params)` with inputs in declaration order and bound parameters by name.
Each target is an `OutputPath`.

- For a [container](../spec.md#terms), the handler supplies a private selection holding only the declared reads.
- A [path type](types.md#path-types) supplies the paths.
- An opaque input is the value itself.

## Return values

The declaration fixes the return shape for every call. In the example, `read_frame` returns a DataFrame,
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

The step MAY add, remove or replace fields in its private selection. For example, assigning
`frame["ratio"] = column` affects only that frame. To add the column to the plan’s frame, return
`{"out": column}` as a declared write. A step MAY also return its edited frame as a declared new output.

## Representations and conversions

- A field can hold data in memory, a deferred computation or a handle to external storage. The planner
  does not track this representation as part of the type or field.
- The engine passes values through without converting or rechunking them. Steps MAY convert data.
  Handlers MAY convert elements when selecting or adding fields.
- A step that accepts only some representations checks its inputs before computing and raises on any
  unsupported representation. A step that checks nothing accepts all representations.
- A step that accepts several representations MUST give the same result for each, within its documented tolerance.
- A step SHOULD document which representations it accepts and the dtypes it writes. It SHOULD NOT promise
  a particular conversion cost.

## What a step guarantees

1. A step MUST return exactly its declared writes and new outputs. Each new output MUST have its declared type
   and fields. Two outputs MUST NOT share a container. Their elements MAY share storage.
2. All selected data is borrowed, including metadata and nested values. A step MUST NOT mutate borrowed
   data or opaque inputs. It MAY modify private working data, such as a copy of a column.
3. A step MUST read only its inputs and parameters and write only its targets. It MUST NOT retain input
   references outside its results. Results MAY share storage or deferred computations with inputs.
   These rules also apply to deferred work.

Even at its last use, an intermediate column can still share storage with the caller. Dropping the
original field does not make the column safe to modify. See [runtime checks](../spec.md#runtime-checks).

## Load and write steps

**Loading**

- A load of a [path type](types.md#path-types) declares its output with `SameFieldsAs`.
  For plain `InputPaths`, see [planning checks](../spec.md#planning-checks).
- The step opens the paths. Its parameters determine how each field is read.
- A load step MAY inspect storage metadata to refuse an unsupported read.
- A lazy reader MAY read its source more than once.

**Writing**

- A write step uses the supplied path and its documented format.
- A write step MUST NOT replace an existing path: it creates its target so that an existing one fails, for example with
  `os.mkdir` or `open(path, "x")`.
- Write steps run in plan order. A lazy field is computed when written, so its sources MUST stay readable
  until then.

> **Why:** the engine checks each target again just before its step runs, but only the write itself can close
> the gap between that check and the write.

## Registering and finding steps

- A step name MUST be registered only once per process, even for the same definition.
- A package exposes its steps through the `annchain.steps` entry point group, each entry point a module that registers
  steps.
- `installed_steps()` lists installed steps. `get_step(name)` finds a step, loading the group if the step is
  not registered yet.
