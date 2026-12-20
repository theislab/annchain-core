# Frequently asked questions

## Where does a plan end?

Keep steps in one plan when they can share objects in memory. Split the plan when you want to save a
result and run the next part independently. A later plan loads the files the earlier plan wrote.

For example, the [quickstart](quickstart.md) saves a PCA projection in `prep`. You can rerun `scaled`
with different parameters without fitting PCA again. If you only need the projection in the same Python
process, request it with `returns={"adata": [["obsm", "pca"]]}`.

## Can a step return a fitted model?

Yes. Declare `outputs={"model": Model}` on the step and use `returns={"model": None}` to get the model
from `Plan.run()`. Another step in the same plan can also take it as an input.

For training, plotting or reporting in a separate process, write the data that process needs to a target.
A custom write step can also save a model or a figure to a declared `OutputPath`.

## How do I run a chain with Nextflow?

Use one task per plan. Let the workflow schedule tasks, manage resources and decide when to reuse a
previous result. Each plan runs its steps together in one process.

For the two plans in the [quickstart](quickstart.md), check the chain before submitting tasks if the input
paths in the file are available.

```bash
annchain check plans.yml
```

Once `prep` has finished, its output and the original data can be staged together in the working directory
of the `scaled` task. Run this command there with a copy of `plans.yml`.

```bash
annchain chain -f plans.yml --plan scaled \
  --input cells='[cells.zarr, pca.zarr]' \
  --target out/scaled.zarr=scaled.zarr
```

`--input` replaces a named input. The left side of `--target` identifies a target relative to the plan file.
The replacement paths are relative to the task’s working directory. The selected plan checks these files
before running. The workflow can then collect `scaled.zarr`.

## How do I retry a failed plan?

Check which targets exist, including any partial output from the failed step. Earlier steps and plans
may have finished successfully. If `prep` succeeded and `scaled` failed, keep the PCA store and give
`scaled` a fresh target.

```bash
annchain chain -f plans.yml --plan scaled --target out/scaled.zarr=out/retry.zarr
```

Use `overwrite: true` only if you intend to discard the existing target. The engine removes it just
before the writing step runs. If that step fails, the previous target is already gone.

## Why must a write step check the target again?

Another process can create the target between the engine’s check and the write. Create the target
with an operation that fails if it already exists, such as `open(path, "x")` for a file or `os.mkdir(path)`
for a directory. This also applies to `overwrite`. The engine removes the old target before calling the step.

## Why can a step fail after the plan passes its checks?

The planner can check field names from declarations and file metadata. It cannot tell whether a later step
will receive a dense array, a sparse matrix or a lazy array. A step that requires a particular representation
checks it when it runs. The [checks guide](checks.md) shows how to handle several representations.

## Can I change a field in place on its last use?

No. A step can return a column under a new name without copying it. Even after the plan drops the
original field, that column can still share storage with the caller. Copy the data you will change,
or copy each block inside a Dask task.

Assigning `frame["ratio"] = column` replaces a column in the step’s private frame. To add it to the
plan’s frame, return `{"out": column}` as a declared write. A handler may block attempts to change
borrowed data or isolate them in a copy. If a write reaches shared storage, it can affect the caller
even when the step fails. See the [step guarantees](spec/steps.md#what-a-step-guarantees).

## Why didn’t memory usage fall after the last read?

The engine [releases fields](spec.md#execution-state-and-memory) by dropping its references to them.
A caller, a returned value or a deferred computation can still hold the data. For example, a lazy
result can depend on the input array until it is computed.
