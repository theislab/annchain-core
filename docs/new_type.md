# A type of your own

A worked example: pandas DataFrames as a type whose fields are columns, a step that adds a column, and the load and
write steps that bring a frame in and out of a plan, stored in zarr as anndata writes it. It uses only the public API, and it is the test suite’s
`tests/frames.py`.

- `register_type` names the class and gives its field handler: `parse` reads a field from a plan (`[ratio]`),
  `fields` lists a value's fields, `select` gives a step only the fields it reads, and `put` adds one.
- `fields` lists column names directly from `frame.columns`. The engine calls `get` on a selected frame
  before and after the step to check for replacements. `same_element` handles pandas returning a fresh
  Series for the same column.
- The load reads a `FramePaths`, a path type: an `InputPaths` subclass registered with a read-only handler, one
  without `get` or `put`, whose `fields` lists a store's columns from its metadata. The planner refuses a plan reading a column that is not there before anything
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
