# Use cases

Five analyses written as annchain chains, each with what exists today and what it still needs. The pattern is the same
throughout: the project computes its choices (which genes, which groups are held out) from metadata in its own code and
writes them into the chain; annchain checks the chain before anything runs; data enters each plan through a load step,
passes between its steps in memory, and leaves through write steps, as stores later plans load.

## 1. Plates, a split, a PCA fitted on the training cells

Data like Tahoe-100M, a public drug-perturbation atlas of about 100 million cells: one zarr file (a base) per plate, the
same genes in each, `obs` with `drug`, `cell_line` and `plate`. The split must hold out the same drugs on every plate,
and the PCA must see only training cells, from all plates.

The split is shared by naming the held-out groups: `preprocess.py` reads every plate’s `obs["drug"]` (metadata only),
picks the test and validation drugs once and writes them into each plate’s `add_split_labels`. The same list gives the
same labels on every plate, so no plate needs another’s data, and each plate’s plan can run as its own task:

```yaml
plans:
  labels_plate1:
    inputs: {plate: plates/plate1.zarr}
    steps:
      - {step: "anndata:load", inputs: {source: plate}, fields: [[obs, drug]]}
      - {step: "anndata:add_split_labels", inputs: {adata: adata}, group_by: [[obs, drug]], test: [d3, d7], val: [d8], out: [obs, split]}
      - {step: "anndata:add_mask", inputs: {adata: adata}, use: [obs, split], values: [train], out: [obs, is_fit]}
      - {step: "anndata:write", inputs: {adata: adata}, target: prep/plate1.labels.zarr, fields: [[obs, split], [obs, is_fit]]}
  labels_plate2:
    inputs: {plate: plates/plate2.zarr}
    steps:
      - {step: "anndata:load", inputs: {source: plate}, fields: [[obs, drug]]}
      - {step: "anndata:add_split_labels", inputs: {adata: adata}, group_by: [[obs, drug]], test: [d3, d7], val: [d8], out: [obs, split]}
      - {step: "anndata:add_mask", inputs: {adata: adata}, use: [obs, split], values: [train], out: [obs, is_fit]}
      - {step: "anndata:write", inputs: {adata: adata}, target: prep/plate2.labels.zarr, fields: [[obs, split], [obs, is_fit]]}
```

The PCA must see every plate’s training cells, so one step reads all plates. Each plate is loaded with X lazy and its
labels store after it; `anndata:concat` takes them as a `dict` of AnnData, one plan object per plate, and stacks them, X still
a dask array; the PCA is scanpy’s on dask, so annchain needs no PCA of its own:

```python
from annchain import InputPaths, Plan
from annchain import load


def read_fields(paths, **params):
    return Plan(
        {"source": InputPaths(paths)},
        [{"step": load, "inputs": {"source": "source"}, **params}],
        returns={"adata": None},
    ).run()["adata"]


plates = {
    p: read_fields(
        [f"plates/{p}.zarr", f"prep/{p}.labels.zarr"],
        fields=[["layers", None], ["obs", "is_fit"]],
        lazy=[["layers", None]],
    )
    for p in ["plate1", "plate2"]
}
Plan(
    plates,
    [
        {"step": "anndata:concat", "inputs": {"parts": {p: p for p in plates}}, "label": "plate", "index_unique": "-"},
        {
            "step": "anndata:add_pca",
            "inputs": {"adata": "adata"},
            "use": ["layers", None],
            "mask_obs": ["obs", "is_fit"],
            "out": ["obsm", "pca"],
            "n_comps": 5,
        },
        {
            "step": "anndata:write",
            "inputs": {"adata": "adata"},
            "target": "prep/pca.zarr",
            "fields": [["obs", "plate"], ["obsm", "pca"], ["varm", "pca"], ["uns", "pca"]],
        },
    ],
).run()
```

The store is written for the stacked object, whose names are the plates’ cell names with the plate appended
(`c0-plate1`). It holds the obs and var names, so training code loads it on its own, the projection left on
disk:

```python
pcs = read_fields("prep/pca.zarr", fields=[["obsm", "pca"], ["obs", "plate"]], backed=[["obsm", "pca"]])
```

- Exists: `add_split_labels`, `add_mask`, loads and writes, `concat` of a dict of plates, `add_pca` on lazy X
  (scanpy's covariance PCA on dask), chains of plans, `--plan` for one task per plan.
- Needs: a step that gathers several loaded objects into one collection, so the PCA plan can be YAML too. Projections
  per plate, as stores that load with each plate, need a selection by plate that does not read X.
- Splitting the PCA's passes into per-plate plans (partial covariances written per plate, merged in a later plan) would
  run plates as separate tasks, but needs partial results scanpy does not expose: worth it only if one task reading
  every plate lazily is too slow.

## 2. Spatial graphs for a GNN

A model of cell interactions in spatial transcriptomics, as in interscale, a graph neural network (GNN) project. Spatial
samples are in one zarr file with `obs["sample"]`. Training reads cells, a kNN graph in expression space, a spatial
graph within each sample, and holds out whole samples:

```yaml
inputs: {tissue: data/tissue.zarr}
steps:
  - {step: "anndata:load", inputs: {source: tissue}, fields: [[layers, null], [obs, sample], [obsm, spatial]]}
  - {step: "anndata:select", inputs: {adata: adata}, outputs: {selected: panel}, axis: var, names: [m0, m1, m3, m5]}
  - {step: "anndata:add_normalized", inputs: {adata: panel}, use: [layers, null], out: [layers, lognorm]}
  - {step: "anndata:add_pca", inputs: {adata: panel}, use: [layers, lognorm], out: [obsm, pca], n_comps: 3}
  - {step: "anndata:add_split_labels", inputs: {adata: panel}, group_by: [[obs, sample]], test: [s4], val: [s9], out: [obs, split]}
  - {step: "anndata:write", inputs: {adata: panel}, target: prep/panel.zarr}
```

`preprocess.py` writes the gene list into `select`. The graphs (scanpy’s neighbors on `[obsm, pca]`, squidpy’s spatial
neighbors per sample) are the project’s own steps, declared like any other and adding `obsp` fields; they go before the
write. `select` makes a new object, so the write takes all of it and the store is a complete AnnData. The training
command loads it with X left on disk and builds its batches from it, for example with geome, a library that makes
PyTorch Geometric graphs from AnnData:

```python
panel = read_fields("prep/panel.zarr", backed=[["layers", None]])
```

- Exists: loads and writes, `select`, `add_normalized`, `add_pca`, `add_split_labels`, the chain.
- Needs: the graph steps, in the project. `select` reads the whole object and makes a new one: for a large tissue,
  select the genes in the training loader instead (reading only those columns).

## 3. Flow cytometry: aligning two panels

Two panels (HID, Sakurai) measure partly different markers, some under other names. `preprocess.py` decides the marker
order and the renames (`CD41a` to `CD41`, `EPCR` to `CD201`) from the two `var` tables and writes them in:

```yaml
inputs: {hid: data/hid.zarr, sakurai: data/sakurai.zarr}
steps:
  - {step: "anndata:load", inputs: {source: hid}, outputs: {adata: hid_cells}}
  - {step: "anndata:load", inputs: {source: sakurai}, outputs: {adata: sakurai_cells}}
  - {step: "anndata:select", inputs: {adata: hid_cells}, outputs: {selected: hid_panel}, axis: var, names: [CD34, CD41a, EPCR, CD38, CD90], rename: {CD41a: CD41, EPCR: CD201}}
  - {step: "anndata:select", inputs: {adata: sakurai_cells}, outputs: {selected: sakurai_panel}, axis: var, names: [CD34, CD41, CD201, CD38, CD90]}
  - {step: "anndata:add_split_labels", inputs: {adata: hid_panel}, group_by: [[obs, donor]], test: [D3], out: [obs, split]}
  - {step: "anndata:add_mask", inputs: {adata: hid_panel}, use: [obs, split], values: [train], out: [obs, is_fit]}
  - {step: "anndata:add_zscore", inputs: {adata: hid_panel}, use: [layers, null], mask_obs: [obs, is_fit], out: [layers, z]}
  - {step: "anndata:add_whitening", inputs: {adata: hid_panel}, use: [layers, z], mask_obs: [obs, is_fit], out: [layers, state]}
  - {step: "anndata:write", inputs: {adata: hid_panel}, target: prep/hid.zarr}
  - {step: "anndata:write", inputs: {adata: sakurai_panel}, target: prep/sakurai.zarr}
```

A few dozen markers: everything fits in memory and one plan is right. Both panels come out with the same markers in
the same order. The z-score and whitening statistics are in `uns` under their keys, for the training command to map
predictions back.

- Exists: all of it.
- Needs: inverse transforms, from the package whose steps fitted them (`annchain`).

## 4. A two-pass groupby at scale

Per-group means of X (pseudobulk, condition means), when X is large. Pass 1 streams X and keeps per-group sums for each
part of the rows; pass 2 adds them up. annchain-bench, annchain’s benchmark repository, measured two forms, with its own
groupby steps:

- **One plan** (pass 1 and 2 in one process): the partial sums are an intermediate, never written. Fast, as long as
  one process may read all of X.
- **Two plans**: pass 1 writes the partial sums (small), pass 2 loads them. Memory is the partial sums plus the chunks
  of X dask holds, at any number of cells. Both passes are scanpy's `aggregate`, on dask in pass 1.

When the two-plan form is faster, and when it is not:

- **Faster** when pass 1 runs as several tasks at once, each over a range of rows or one plate (pass 2 is tiny); when
  the in-memory version would page or run out of memory; when only pass 2 changes (a different grouping of the same
  partials, a different normalisation of the sums), because pass 1 is done and resumes.
- **Not faster** in one process: there the file boundary only adds a write and a read of the (small) partial sums.
- Running pass 1 as several tasks means the merge reads several partial stores; as in use case 1, gathering them is
  Python, or a small script over the partial stores (annchain-bench's `tahoe.py merge`).

**Measured on Tahoe-100M** (annchain-bench; per-drug means, 8 CPUs per task, plates on a cluster’s shared
filesystem). Twelve of the fourteen plates, 87.9 million cells x 62,710 genes; two plates are left out because reading
them failed on that filesystem.

  | form                                                       | wall time                                                 | peak memory per task |
  | ---------------------------------------------------------- | --------------------------------------------------------- | -------------------- |
  | pass 1, one task per plate, partial sums written (12)      | 4.8 to 12.0 min per plate, 12 min in all, 95 task-minutes | 4.0 to 5.1 GB        |
  | pass 2, the 12 partial stores merged                       | 10.6 s                                                    | 2.5 GB               |
  | plates 1, 2, 4: two passes, in parallel                    | 9.2 min (the slowest plate) + 4.3 s                       | 4.6 GB               |
  | plates 1, 2, 4: one process, nothing written but the means | 20.7 min                                                  | 4.6 GB               |

The two forms give the same means (same checksum). Memory per process is the same, a few GB for plates of 5 to 7
million cells (X alone would be about 50 GB in memory); the time difference is the parallel pass 1: 2.2x on three
plates, and about 8x on twelve (95 task-minutes against 12 minutes).

**Synthetic data** (1,000 genes, 5% non-zero, 50 groups, with a PCA; median of 3 warm runs on one node):

  | cells     | two plans, streaming | one plan, in memory |
  | --------- | -------------------- | ------------------- |
  | 200,000   | 4.6 s, 628 MB        | 6.1 s, 650 MB       |
  | 1,000,000 | 11.5 s, 955 MB       | 23.8 s, 1.7 GB      |

Here streaming is faster in one process too, because dask reads and sums chunks on several threads; it makes many more
file requests: at a million cells about 26,800 opens and 26,800 reads (a file open per chunk read) against about 470
and 440 for the plan that loads X once; at 20,000 cells, 1,300 opens against 460. A rerun on another node, counting
opens, is slower throughout (28 s streaming against 40 s in memory at a million cells): compare forms
within one run, not across nodes. Raw results: annchain-bench’s `results/`.

- Exists: the plan boundary, lazy loads, writes of the partial sums.
- Needs: the groupby steps are annchain-bench's own, and its chains are not yet written with load and write steps.

## 5. Perturbation models

cf-train trains models of how cells respond to perturbations, and finetunes them. Its prep is project steps, declared
like any other, replacing scripts that write into data files or produce `.npz` files:

- `add_condition_codes(adata; line, pert, is_control, lines, perts, out)`: `[obsm, out]` holds the line code,
  perturbation code and control flag of each cell, `[uns, out]` the vocabularies. `preprocess.py` computes the
  vocabularies and writes them into the chain, so every store and target shares one coding.

- `pseudobulk_deltas(adata; use, line, pert, is_control, mask_obs)`: a new AnnData with one row per line and
  perturbation, X the difference to that line's control mean, `layers["ctrl_mean"]` the mean (scanpy's `aggregate`).
  `mask_obs` keeps held-out cells out of the targets.

- `hvg_per_group(adata; use, group, n_top, mask_obs)` and `score_conditions(pred, truth; ...)`: dataframes, opaque
  values written by the project's own write step.

- Reconstruction targets are `anndata:add_normalized` (`target_sum: 10000`, `log1p: true`).

- Exists: `add_normalized`, `add_split_labels`, `add_mask`, loads and writes.

- Needs: the project steps, in the project. Finetuning and decoder training stay training commands that write model
  folders.
