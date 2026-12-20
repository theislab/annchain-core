# A type of your own

This example implements the [field handler contract](spec/types.md) for pandas DataFrames.
It includes a step that adds a column and steps that read and write frames in zarr using anndata.
The code comes from `tests/frames.py` and uses only the public API.

- `register_type` names the class and gives its field handler: `parse` reads a field from a plan (`[ratio]`),
  `fields` lists a value's fields, `select` gives a step only the fields it reads, and `put` adds one.
- This handler requires unique column names. `select` supplies a private frame. Changes to its columns stay
  local unless returned. The step must leave borrowed column data unchanged.
- The read-only `FramePaths` handler lists stored columns from metadata. The planner can reject a missing
  column before loading data. The load declares `SameFieldsAs("source")` to return the columns it reads.
- The write step creates its `OutputPath` exclusively so it fails if the target already exists.

```{literalinclude} ../tests/frames.py
:language: python
```

The [example plan](spec.md#example) uses these steps to read two columns and write their ratio.

## When does a handler need `project`?

Start with `select`. The engine uses it both to prepare a step’s inputs and to build private plan
containers and results. The DataFrame handler can use the same selection logic for both.

Implement `project(value, fields)` when these operations differ. For example, a type may need to
preserve extra metadata in a whole result while rejecting a whole-object step read that would expose
that metadata. Both methods must isolate field changes. Document any conversions that `select` or
`put` performs so step authors know which representations to expect.
