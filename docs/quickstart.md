# Quickstart

A step declares the fields it reads and writes; the engine gives it only those and keeps only what it declared.

```python
import annchain
from annchain.steps import add_mask, add_split_labels
from annchain_scanpy import add_pca  # the annchain-scanpy plugin

# in memory, like scanpy: written into the AnnData, checked
add_split_labels(adata, group_by=["drug"], shared={"drug": "control"}, out=["obs", "split"])
add_mask(adata, use=["obs", "split"], values=["train", "all"], out=["obs", "is_fit"])
add_pca(adata, use=["layers", None], mask_obs=["obs", "is_fit"], out=["obsm", "pca"], n_comps=30)
```

The same as a chain on a store, checked as a whole before anything runs. The store is only read; the new fields are
written next to it as one small output store:

```yaml
# chain.yml
inputs: {hid: data/hid.zarr}
steps:
  - {step: annchain:add_split_labels, inputs: {adata: hid}, group_by: [drug], shared: {drug: control}, out: [obs, split]}
  - {step: annchain:add_mask, inputs: {adata: hid}, use: [obs, split], values: [train, all], out: [obs, is_fit]}
  - {step: scanpy:add_pca, inputs: {adata: hid}, use: [layers, null], mask_obs: [obs, is_fit], out: [obsm, pca], n_comps: 30}
write: {hid: prep/hid.prep.zarr}
```

```bash
annchain check chain.yml
annchain chain -f chain.yml
annchain fields data/hid.zarr prep/hid.prep.zarr   # where each field is
```

Write only what you need, and split work into plans that pass data through their stores. Each plan runs in memory;
the whole file is checked before any plan runs, and a plan whose outputs already exist is skipped:

```yaml
plans:
  prep:
    inputs: {hid: data/hid.zarr}
    steps:
      - {step: annchain:add_split_labels, inputs: {adata: hid}, group_by: [drug], out: [obs, split]}
      - {step: annchain:add_mask, inputs: {adata: hid}, use: [obs, split], values: [train], out: [obs, is_fit]}
      - {step: scanpy:add_pca, inputs: {adata: hid}, use: [layers, null], mask_obs: [obs, is_fit], out: [obsm, pca]}
    write:  # obs/is_fit is an intermediate: used, never written
      hid: {path: prep/pca.zarr, fields: [[obs, split], [obsm, pca], [varm, pca], [uns, pca]]}
  scaled:
    inputs: {hid: {plan: prep}}  # = [data/hid.zarr, prep/pca.zarr]
    steps:
      - {step: scanpy:add_zscore, inputs: {adata: hid}, use: [obsm, pca], out: [obsm, pca_z]}
    write: {hid: prep/scaled.zarr}
```

```bash
annchain chain -f chain.yml                 # both plans
annchain chain -f chain.yml --plan scaled   # one plan, e.g. as one workflow task
```

Training code reads the base and its output stores as one AnnData, arrays left on disk:
`annchain.open_view("data/hid.zarr", ["prep/hid.prep.zarr"], A.X, A.obsm["pca"], A.obs["split"])`.

The {doc}`design <design>` explains the model behind this; the {doc}`API reference <api>` lists every function.

## Ordering and memory

Use the built-in sort step to order cells by one or more obs columns.
For features, set `axis: var` and name var columns instead.
Ties keep their input order; pairwise matrices follow the permutation on both axes.

```yaml
inputs: {cells: cells.zarr}
steps:
  - step: annchain:sort
    inputs: {adata: cells}
    axis: obs
    by: [split, sample]
write: {sorted: ordered.zarr}
```

`Plan.run()` and `annchain chain` execute eagerly. Removing `write:` keeps
the result in the Python return value; adding it also persists the named result.
A whole-object step such as sort needs the object in memory. To persist between
steps, run them individually with `annchain run` or as separate Nextflow tasks.
For training, `open_view(..., backed=True)` keeps eligible Zarr arrays on disk;
`backed=False` loads the requested fields into memory.
