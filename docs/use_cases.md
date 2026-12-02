# Use cases

Four analyses written as annchain chains, each with what exists today and what it still needs. The pattern is the same
throughout: the project computes its choices (which genes, which groups are held out) from metadata in its own code and
writes them into the chain; annchain checks the chain before anything runs; steps pass data in memory within a plan and
through stores between plans.

## 1. Plates, a split, a PCA fitted on the training cells

Tahoe-style data: one store per plate, the same genes in each, `obs` with `drug`, `cell_line` and `plate`. The split
must hold out the same drugs on every plate, and the PCA must see only training cells, from all plates.

The split is shared by naming the held-out groups: `preprocess.py` reads every plate’s `obs["drug"]` (metadata only),
picks the test and validation drugs once and writes them into each plate’s `add_split_labels`. The same list gives the
same labels on every plate, so no plate needs another’s data.

The PCA must see every plate’s training cells, so one step reads all plates. With the plates lazy, that is scanpy’s PCA
on a dask concatenation of their training rows: dask makes the per-plate passes, so annchain needs no PCA steps of its
own:

```yaml
plans:
  labels_plate1:                   # one plan per plate, run in parallel; labels_plate2, ... the same
    inputs: {plate1: plates/plate1.zarr}
    steps:
      - {step: add_split_labels, inputs: {adata: plate1}, group_by: [drug], test: [d03, d17], val: [d08], out: [obs, split]}
      - {step: add_mask, inputs: {adata: plate1}, use: [obs, split], values: [train], out: [obs, is_fit]}
    write: {plate1: prep/plate1.labels.zarr}
  pca:
    inputs: {plates: [{plan: labels_plate1}, {plan: labels_plate2}]}  # sketch: list inputs do not exist yet
    steps:
      - {step: add_pca, inputs: {adata: plates}, use: [layers, null], mask_obs: [obs, is_fit], out: [obsm, pca], n_comps: 50}
    write: {plates: prep/pca}       # one output store per plate
```

- Exists: `add_split_labels`, `add_mask`, `add_pca` on lazy X (scanpy's covariance PCA on dask), chains of plans,
  `--plan` for one task per plan.
- Needs: **list inputs**, one step input bound to several objects, each given lazily, with one output store per
  object. That is issue #6 (one PCA fit across plates). With list inputs, `concat` becomes a step too.
- Splitting the PCA's passes into per-plate plans (partial covariances written per plate, merged in a later plan) would
  run plates as separate tasks, but needs partial results scanpy does not expose: worth it only if one task reading
  every plate lazily is too slow.
- If the plates fit in memory together, the short version is `concat` (needs list inputs) then the steps of one plan.

## 2. interscale: spatial graphs for a GNN

Spatial samples, each a store or one store with `obs["sample"]`. Training reads cells, a kNN graph in expression space,
a spatial graph within each sample, and holds out whole samples.

```yaml
inputs: {tissue: data/tissue.zarr}
steps:
  - {step: select, inputs: {adata: tissue}, outputs: {selected: panel}, axis: var, names: [...]}   # from preprocess.py
  - {step: add_normalized, inputs: {adata: panel}, use: [layers, null], out: [layers, lognorm]}
  - {step: add_pca, inputs: {adata: panel}, use: [layers, lognorm], out: [obsm, pca], n_comps: 30}
  - {step: add_neighbors, inputs: {adata: panel}, use: [obsm, pca], out: [obsp, knn]}
  - {step: add_spatial_neighbors, inputs: {adata: panel}, use: [obsm, spatial], library: [obs, sample], radius: 50}
  - {step: add_split_labels, inputs: {adata: panel}, group_by: [sample], test: [s04], val: [s09], out: [obs, split]}
write: {panel: prep/panel.zarr}
```

The training command opens the result as one AnnData with `annchain.open_view`, X and the graphs left on disk, and
builds its batches (geome’s tile loader) from it.

- Exists: `select`, `add_normalized`, `add_pca`, `add_split_labels`, the chain; `add_neighbors` and
  `add_spatial_neighbors` as project steps (scanpy, squidpy), as in the demo repository.
- Needs: nothing for this chain. `select` makes a new base, written whole: for a large tissue, select the genes in
  the training loader instead (reading only those columns), or write `select`'s output in small row chunks.

## 3. Flow cytometry: aligning two panels

Two panels (HID, Sakurai) measure partly different markers, some under other names. `preprocess.py` decides the marker
order and the renames (`CD41a` to `CD41`, `EPCR` to `CD201`) from the two `var` tables and writes them in:

```yaml
inputs: {hid: data/hid.zarr, sakurai: data/sakurai.zarr}
steps:
  - {step: select, inputs: {adata: hid}, outputs: {selected: hid_panel}, axis: var, names: [...], rename: {CD41a: CD41, EPCR: CD201}}
  - {step: select, inputs: {adata: sakurai}, outputs: {selected: sakurai_panel}, axis: var, names: [...]}
  - {step: add_split_labels, inputs: {adata: hid_panel}, group_by: [donor], test: [D3], out: [obs, split]}
  - {step: add_mask, inputs: {adata: hid_panel}, use: [obs, split], values: [train], out: [obs, is_fit]}
  - {step: add_zscore, inputs: {adata: hid_panel}, use: [layers, null], mask_obs: [obs, is_fit], out: [layers, z]}
  - {step: add_whitening, inputs: {adata: hid_panel}, use: [layers, z], mask_obs: [obs, is_fit], out: [layers, state]}
write: {hid_panel: prep/hid.zarr, sakurai_panel: prep/sakurai.zarr}
```

A few dozen markers: everything fits in memory and one plan is right. The z-score and whitening statistics are in `uns`
under their keys, for the training command to map predictions back.

- Exists: all of it.
- Needs: the inverse transforms as a helper (design doc, Open).

## 4. A two-pass groupby at scale

Per-group means of X (pseudobulk, condition means), when X is large. Pass 1 streams X and keeps per-group sums for each
part of the rows; pass 2 adds them up. annchain-bench has both forms:

- **One plan** (pass 1 and 2 in one process): the partial sums are an intermediate, never written. Fast, as long as
  one process may read all of X.
- **Two plans** (`chains/large_streaming.yml`): pass 1 writes the partial sums (small), pass 2 reads them back. Memory
  is the partial sums plus the chunks of X dask holds, at any number of cells. Both passes are scanpy's `aggregate`,
  on dask in pass 1.

When the two-plan form is faster, and when it is not:

- **Faster** when pass 1 runs as several tasks at once, each over a range of rows or one plate (pass 2 is tiny); when
  the in-memory version would page or run out of memory; when only pass 2 changes (a different grouping of the same
  partials, a different normalisation of the sums), because pass 1 is done and resumes.
- **Not faster** in one process with data that fits: streaming reads X once per pass, the in-memory version once.
- Running pass 1 as several tasks needs list inputs for the merge (as in use case 1).

The measurements (file requests, peak memory, wall time, at 20,000, 200,000 and 1,000,000 cells) are in
annchain-bench’s `results/`.
