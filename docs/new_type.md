# A type of your own

This example implements the [field handler contract](spec/types.md) for pandas DataFrames.
It includes a step that adds a column and steps that read and write frames in zarr using anndata.
The code comes from `tests/frames.py` and uses only the public API.

- `register_type` names the class and gives its field handler: `parse` reads a field from a plan (`[ratio]`),
  `fields` lists a value's fields, `select` gives a step only the fields it reads, and `put` adds one.
- This handler requires unique column names. `select` supplies a private frame. Changes to its columns stay
  local unless returned. The step must leave borrowed column data unchanged.
- The load reads a `FramePaths`, a path type: an `InputPaths` subclass registered with a read-only handler, one
  without `put`, whose `fields` lists a store's columns from its metadata. The planner refuses a plan reading a column that is not there before anything
  runs, and the load's output is `SameFieldsAs(input)`: the columns it reads.
- The write takes an `OutputPath`: a path that must not exist.

```{literalinclude} ../tests/frames.py
:language: python
```

A plan reads two columns, adds their ratio and writes it:

```yaml
inputs: {counts: counts.zarr}
steps:
  - {step: "example:read_frame", inputs: {source: counts}, fields: [[hits], [total]]}
  - {step: "example:ratio", inputs: {frame: frame}, num: [hits], den: [total], out: [ratio]}
  - {step: "example:write_frame", inputs: {frame: frame}, target: ratio.zarr, fields: [[ratio]]}
```

A later plan can read `ratio.zarr` before it exists: its columns are what this plan writes.
