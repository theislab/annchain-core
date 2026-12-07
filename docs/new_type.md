# A type of your own

A worked example: pandas DataFrames as a type whose fields are columns, a step that adds a column, and the load and
write steps that bring a frame in and out of a plan, stored in zarr as anndata writes it. It uses only the public API, and it is the test suite’s
`tests/frames.py`.

- `register_type` names the class and gives its field handler: `parse` reads a field from a plan (`[ratio]`),
  `fields` lists a value's fields, `select` gives a step only the fields it reads, and `put` adds one.
- The load reads a `FramePaths`, a path type: an `InputPaths` subclass registered with a read-only handler, one
  without `put`, whose `fields` lists a store's columns from its metadata. The planner refuses a plan reading a column that is not there before anything
  runs, and the load's output is `same_fields_as` its input: the columns it reads.
- The write takes an `OutputPath`: a path that must not exist, published once every step of the plan has run.

```{literalinclude} ../tests/frames.py
:language: python
```

A plan reads two columns, adds their ratio and writes it:

```yaml
inputs: {counts: counts.zarr}
steps:
  - {step: "example:read_frame", inputs: {source: counts}, fields: [[hits], [total]]}
  - {step: "example:add_ratio", inputs: {frame: frame}, num: [hits], den: [total], out: [ratio]}
  - {step: "example:write_frame", inputs: {frame: frame}, target: ratio.zarr, fields: [[ratio]]}
```

`add_ratio` also runs on a DataFrame in Python, `add_ratio(frame, num=["hits"], den=["total"], out=["ratio"])`, and
adds only `ratio`. A later plan can read `ratio.zarr` before it exists: its columns are what this plan writes.
