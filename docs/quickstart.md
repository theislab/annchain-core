# Quickstart

A step declares the fields it reads and adds; the engine gives it only those, read-only, and keeps only what it
declared. AnnData’s load, write, select, sort and concat are in `annchain.anndata`; the analysis steps are the
`annchain-anndata` package.

```python
from annchain_anndata import add_mask, add_pca, add_split_labels

# in memory, like scanpy: added to the AnnData, checked
add_split_labels(adata, group_by=["drug"], shared={"drug": "control"}, out=["obs", "split"])
add_mask(adata, use=["obs", "split"], values=["train", "all"], out=["obs", "is_fit"])
add_pca(adata, use=["layers", None], mask_obs=["obs", "is_fit"], out=["obsm", "pca"], n_comps=30)
```

The same as a plan on a store, checked as a whole before anything runs. Data enters through `anndata:load`, which reads
only the fields it lists, and leaves through `anndata:write`, which writes only the fields it lists to a new store
next to the untouched data:

```yaml
# chain.yml
inputs: {cells: data/cells.zarr}
steps:
  - {step: "anndata:load", inputs: {source: cells}, fields: [[obs, drug], [layers, null]]}
  - {step: "anndata:add_split_labels", inputs: {adata: adata}, group_by: [drug], shared: {drug: control}, out: [obs, split]}
  - {step: "anndata:add_mask", inputs: {adata: adata}, use: [obs, split], values: [train, all], out: [obs, is_fit]}
  - {step: "anndata:add_pca", inputs: {adata: adata}, use: [layers, null], mask_obs: [obs, is_fit], out: [obsm, pca], n_comps: 30}
  - {step: "anndata:write", inputs: {adata: adata}, target: prep/pca.zarr, fields: [[obs, split], [obsm, pca], [varm, pca], [uns, pca]]}
```

`obs/is_fit` is an intermediate: used, never written. A target is written once: a plan whose target exists is refused
before it runs, and every target of a plan is published only once all its steps have run.

```bash
annchain check chain.yml
annchain chain -f chain.yml
```

A load step tells the planner, from metadata alone, which fields its output has and in which form, so each reader is
checked before anything runs. For what `anndata:load` reads and how (`lazy: [[layers, null]]` for a PCA that streams
X), see the [AnnData page](anndata.md).

Split work into plans linked by paths. A later plan reads what an earlier plan writes, a base and its stores as one
AnnData; the whole file is checked before any plan runs:

```yaml
plans:
  prep:
    inputs: {cells: data/cells.zarr}
    steps:
      - {step: "anndata:load", inputs: {source: cells}, fields: [[obs, drug], [layers, null]], lazy: [[layers, null]]}
      - {step: "anndata:add_split_labels", inputs: {adata: adata}, group_by: [drug], out: [obs, split]}
      - {step: "anndata:add_mask", inputs: {adata: adata}, use: [obs, split], values: [train], out: [obs, is_fit]}
      - {step: "anndata:add_pca", inputs: {adata: adata}, use: [layers, null], mask_obs: [obs, is_fit], out: [obsm, pca]}
      - {step: "anndata:write", inputs: {adata: adata}, target: prep/pca.zarr, fields: [[obs, split], [obsm, pca], [varm, pca], [uns, pca]]}
  scaled:
    inputs: {cells: [data/cells.zarr, prep/pca.zarr]}
    steps:
      - {step: "anndata:load", inputs: {source: cells}, fields: [[obsm, pca]]}
      - {step: "anndata:add_zscore", inputs: {adata: adata}, use: [obsm, pca], out: [obsm, pca_z]}
      - {step: "anndata:write", inputs: {adata: adata}, target: prep/scaled.zarr, fields: [[obsm, pca_z], [uns, pca_z]]}
```

```bash
annchain chain -f chain.yml                 # both plans
annchain chain -f chain.yml --plan scaled   # one plan, e.g. as one workflow task
```

A workflow engine that stages files elsewhere replaces a plan’s inputs and targets:
`--input cells='[cells.zarr, pca.zarr]' --target prep/scaled.zarr=scaled.zarr`.

Training code reads a base and its stores the same way, arrays left on disk:

```python
from annchain import PathReference
from annchain.anndata import load

adata = load(
    PathReference(["data/cells.zarr", "prep/pca.zarr"]),
    fields=[["obsm", "pca"], ["obs", "split"]],
    backed=[["obsm", "pca"]],
)
```

The {doc}`design <design>` explains the model behind this; the {doc}`API reference <api>` lists every function.

## Ordering

`anndata:sort` orders cells by obs columns (or features by var columns, with `axis: var`); ties keep their input order
and pairwise matrices follow on both axes. It reads the whole object and makes a new one, so load every field it
should carry:

```yaml
inputs: {cells: cells.zarr}
steps:
  - {step: "anndata:load", inputs: {source: cells}}
  - {step: "anndata:sort", inputs: {adata: adata}, by: [split, sample]}
  - {step: "anndata:write", inputs: {adata: sorted}, target: ordered.zarr}
```
