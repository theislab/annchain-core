# Quickstart

annchain runs **steps**: functions that declare which fields of their input they read and which fields they add. A
**field** names one part of an object; for an AnnData it is a JSON list such as `[obsm, pca]`, or `[layers, null]` for
X. The engine gives a step only the fields it reads, read-only, and keeps only the fields it declared. Steps are chained
into a **plan**, which is checked as a whole before anything runs.

AnnData support (its type, `anndata:load`, `anndata:write` and the analysis steps) is the `annchain-anndata` package; see
{doc}`installation`. `annchain list` shows the installed steps. `annchain bind STEP` names a step’s required parameters,
and `annchain bind STEP --set KEY=VALUE ...` shows all its parameters with their defaults and the fields it reads and
writes with those values. The parameters of every AnnData step are listed in the
[annchain-anndata README](https://github.com/theislab/annchain-anndata#steps).

## Bases and stores

annchain never changes a file it reads. Results go to new zarr stores next to the data:

- A **base** is any AnnData file (zarr or `.h5ad`) with obs and var names. It is read as it is.
- A **store** is what `anndata:write` writes for one base: some fields, with the obs and var names. A load reads
  `[base, *stores]` as one AnnData, and refuses a store of another shape than its base.

A written store holds the obs and var names, so it can also be a base on its own. The `data/cells.zarr` below is one.

## Make some data

A small AnnData: 200 cells, 50 genes, and a `drug` column. `write` is the `anndata:write` step called directly: it
writes `adata` to a new store and refuses a target that exists.

```python
import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
from annchain_anndata import write

rng = np.random.default_rng(0)
n_cells, n_genes = 200, 50
drugs = ["control", "d1", "d2", "d3", "d4", "d5"]
adata = ad.AnnData(
    X=sp.csr_matrix(rng.poisson(2, size=(n_cells, n_genes)).astype(np.float32)),
    obs=pd.DataFrame(
        {"drug": pd.Categorical(rng.choice(drugs, n_cells))},
        index=[f"cell{i}" for i in range(n_cells)],
    ),
    var=pd.DataFrame(index=[f"gene{i}" for i in range(n_genes)]),
)
write(adata, target="data/cells.zarr")
```

In Python, relative paths are relative to the working directory. In a plan file they are relative to the file.

## Steps in memory

A step called on an AnnData adds its fields to it, like scanpy:

```python
from annchain_anndata import add_mask, add_pca, add_split_labels

add_mask(adata, use=["obs", "drug"], values=["control"], out=["obs", "is_control"])
add_split_labels(
    adata, group_by=[["obs", "drug"]], shared=["obs", "is_control"], test=["d1"], val=["d2"], out=["obs", "split"]
)
add_mask(adata, use=["obs", "split"], values=["train", "all"], out=["obs", "is_fit"])
add_pca(adata, use=["layers", None], mask_obs=["obs", "is_fit"], out=["obsm", "pca"], n_comps=10)
```

- `add_mask` makes a boolean obs column: `is_control` is true where `drug` is one of `values`.
- `add_split_labels` writes a label per cell into the obs column `split`. With `group_by=[["obs", "drug"]]`, whole
  drugs are held out: cells of `d1` get `test`, cells of `d2` get `val`, the rest get `train`. Cells where the mask
  `shared` is true (here the controls) get `all`: they belong to every split, as controls often do. The column's categories are
  `train`, `val`, `test`, `all` and `none`; this step never assigns `none`.
- The second `add_mask` makes `is_fit`: true where `split` is one of `values`. `[train, all]` selects the
  training cells and the shared controls.
- `add_pca` fits a PCA on the `is_fit` cells and projects every cell into `obsm["pca"]`. `n_comps` is capped by the
  number of fitted cells and of genes.

## The same as a plan

A plan names its inputs and lists its steps. Data enters through `anndata:load`, which reads only the fields it lists,
and leaves through `anndata:write`, which writes only the fields it lists to a new store:

```yaml
# chain.yml
inputs: {cells: data/cells.zarr}
steps:
  - {step: "anndata:load", inputs: {source: cells}, fields: [[obs, drug], [layers, null]]}
  - {step: "anndata:add_mask", inputs: {adata: adata}, use: [obs, drug], values: [control], out: [obs, is_control]}
  - {step: "anndata:add_split_labels", inputs: {adata: adata}, group_by: [[obs, drug]], shared: [obs, is_control], test: [d1], val: [d2], out: [obs, split]}
  - {step: "anndata:add_mask", inputs: {adata: adata}, use: [obs, split], values: [train, all], out: [obs, is_fit]}
  - {step: "anndata:add_pca", inputs: {adata: adata}, use: [layers, null], mask_obs: [obs, is_fit], out: [obsm, pca], n_comps: 10}
  - {step: "anndata:write", inputs: {adata: adata}, target: prep/pca.zarr, fields: [[obs, split], [obsm, pca], [varm, pca], [uns, pca]]}
```

Each step binds its inputs to named objects: `inputs: {adata: adata}` gives the step’s `adata` input the object called
`adata`, which the load made (a step’s new output is named after it, unless `outputs:` renames it). `[obs, is_fit]` is
an intermediate: used, never written. A target is written once: a plan whose target exists is refused before it runs, unless the target is marked
`{path: ..., overwrite: true}`, which replaces it when its step runs.

```bash
annchain check chain.yml
annchain chain -f chain.yml
```

`annchain check` reports every problem at once, or prints one JSON line per step: the plan, the step and its
implementation, and the fields it reads and writes, per input.

A load tells the planner, from metadata alone, which fields its output has and in which form, so each reader is checked
before anything runs. For what `anndata:load` reads and how (`lazy: [[layers, null]]` for a PCA that streams X), see the
[annchain-anndata](https://github.com/theislab/annchain-anndata#bases-and-stores) README.

## Load a base and its stores

`load` reads the base and the store the plan wrote as one AnnData. `backed` leaves `[obsm, pca]` on disk, as a zarr
array:

```python
from annchain import InputPaths
from annchain_anndata import load

adata = load(
    InputPaths(["data/cells.zarr", "prep/pca.zarr"]),
    fields=[["obs", "drug"], ["obs", "split"], ["obsm", "pca"]],
    backed=[["obsm", "pca"]],
)
```

A field may be in only one of the paths. A store written from a base and its stores is another store of that base.

## Several plans

Split work into plans linked by paths. A later plan reads what an earlier plan writes; the whole file is checked before
any plan runs:

```yaml
# plans.yml
plans:
  prep:
    inputs: {cells: data/cells.zarr}
    steps:
      - {step: "anndata:load", inputs: {source: cells}, fields: [[obs, drug], [layers, null]], lazy: [[layers, null]]}
      - {step: "anndata:add_mask", inputs: {adata: adata}, use: [obs, drug], values: [control], out: [obs, is_control]}
      - {step: "anndata:add_split_labels", inputs: {adata: adata}, group_by: [[obs, drug]], shared: [obs, is_control], test: [d1], val: [d2], out: [obs, split]}
      - {step: "anndata:add_mask", inputs: {adata: adata}, use: [obs, split], values: [train, all], out: [obs, is_fit]}
      - {step: "anndata:add_pca", inputs: {adata: adata}, use: [layers, null], mask_obs: [obs, is_fit], out: [obsm, pca], n_comps: 10}
      - {step: "anndata:write", inputs: {adata: adata}, target: out/pca.zarr, fields: [[obs, split], [obsm, pca], [varm, pca], [uns, pca]]}
  scaled:
    inputs: {cells: [data/cells.zarr, out/pca.zarr]}
    steps:
      - {step: "anndata:load", inputs: {source: cells}, fields: [[obsm, pca]]}
      - {step: "anndata:add_zscore", inputs: {adata: adata}, use: [obsm, pca], out: [obsm, pca_z]}
      - {step: "anndata:write", inputs: {adata: adata}, target: out/scaled.zarr, fields: [[obsm, pca_z], [uns, pca_z]]}
```

```bash
annchain chain -f plans.yml                 # both plans
annchain chain -f plans.yml --plan scaled   # one plan, e.g. as one workflow task
```

A workflow engine that stages files elsewhere replaces a plan’s inputs and targets:
`--input cells='[cells.zarr, pca.zarr]' --target out/scaled.zarr=scaled.zarr`.

## Plans in Python

`Plan(inputs, steps, folder=None)` is the same plan in Python:

- `inputs` maps object names to values. A file is `InputPaths(path)` or `InputPaths([base, *stores])`; a string is
  only a string. In-memory values, such as an AnnData, can be inputs too.
- `steps` are dicts, as in YAML, or `PlanStep(step, inputs=..., outputs=None, impl=None, params=None)`.
- `folder` is what relative paths are relative to; by default the working directory.

```python
from annchain import InputPaths, Plan, PlanStep

plan = Plan(
    {"cells": InputPaths("data/cells.zarr")},
    [
        {"step": "anndata:load", "inputs": {"source": "cells"}, "fields": [["obs", "drug"]]},
        PlanStep(
            "anndata:add_mask",
            inputs={"adata": "adata"},
            params={"use": ["obs", "drug"], "values": ["control"], "out": ["obs", "is_control"]},
        ),
        PlanStep(
            "anndata:add_split_labels",
            inputs={"adata": "adata"},
            params={
                "group_by": [["obs", "drug"]],
                "shared": ["obs", "is_control"],
                "test": ["d1"],
                "val": ["d2"],
                "out": ["obs", "split"],
            },
        ),
        PlanStep(
            "anndata:write",
            inputs={"adata": "adata"},
            params={"target": "prep/split.zarr", "fields": [["obs", "split"]]},
        ),
    ],
)
plan.check()  # raises PlanError listing every problem; else what each step reads and writes
plan.run()  # checks again, runs, writes the targets; returns what the last step makes, here nothing
plan.to_yaml("split.yml")  # the plan as a file, its paths relative to the file
```

`Plan.load("chain.yml")` reads a file of one plan, and `Chain.load("plans.yml")` a file of several.

The {doc}`specification <spec>` states the model behind this; the {doc}`API reference <api>` lists every function.

## Ordering

`anndata:sort` orders cells by obs columns, or features by var columns (`by: [[var, gene_ids]]`); ties keep their input order
and pairwise matrices follow on both axes. It reads the whole object and makes a new one, so load every field it
should carry:

```yaml
inputs: {cells: data/cells.zarr}
steps:
  - {step: "anndata:load", inputs: {source: cells}}
  - {step: "anndata:sort", inputs: {adata: adata}, by: [[obs, drug]]}
  - {step: "anndata:write", inputs: {adata: sorted}, target: prep/ordered.zarr}
```
