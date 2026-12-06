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
      - {step: annchain:add_split_labels, inputs: {adata: plate1}, group_by: [drug], test: [d03, d17], val: [d08], out: [obs, split]}
      - {step: annchain:add_mask, inputs: {adata: plate1}, use: [obs, split], values: [train], out: [obs, is_fit]}
    write: {plate1: prep/plate1.labels.zarr}
  pca:
    inputs: {plates: [{plan: labels_plate1}, {plan: labels_plate2}]}  # sketch: list inputs do not exist yet
    steps:
      - {step: scanpy:add_pca, inputs: {adata: plates}, use: [layers, null], mask_obs: [obs, is_fit], out: [obsm, pca], n_comps: 50}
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
  - {step: annchain:select, inputs: {adata: tissue}, outputs: {selected: panel}, axis: var, names: [...]}   # from preprocess.py
  - {step: scanpy:add_normalized, inputs: {adata: panel}, use: [layers, null], out: [layers, lognorm]}
  - {step: scanpy:add_pca, inputs: {adata: panel}, use: [layers, lognorm], out: [obsm, pca], n_comps: 30}
  - {step: scanpy:add_neighbors, inputs: {adata: panel}, use: [obsm, pca], out: [obsp, knn]}
  - {step: squidpy:add_spatial_neighbors, inputs: {adata: panel}, use: [obsm, spatial], library: [obs, sample], radius: 50}
  - {step: annchain:add_split_labels, inputs: {adata: panel}, group_by: [sample], test: [s04], val: [s09], out: [obs, split]}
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
  - {step: annchain:select, inputs: {adata: hid}, outputs: {selected: hid_panel}, axis: var, names: [...], rename: {CD41a: CD41, EPCR: CD201}}
  - {step: annchain:select, inputs: {adata: sakurai}, outputs: {selected: sakurai_panel}, axis: var, names: [...]}
  - {step: annchain:add_split_labels, inputs: {adata: hid_panel}, group_by: [donor], test: [D3], out: [obs, split]}
  - {step: annchain:add_mask, inputs: {adata: hid_panel}, use: [obs, split], values: [train], out: [obs, is_fit]}
  - {step: scanpy:add_zscore, inputs: {adata: hid_panel}, use: [layers, null], mask_obs: [obs, is_fit], out: [layers, z]}
  - {step: scanpy:add_whitening, inputs: {adata: hid_panel}, use: [layers, z], mask_obs: [obs, is_fit], out: [layers, state]}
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
- **Not faster** in one process: there the file boundary only adds a write and a read of the (small) partial sums.
- Running pass 1 as several tasks needs list inputs for the merge (as in use case 1); until then the merge is a small
  script over the partial stores (annchain-bench's `tahoe.py merge`).

**Measured on Tahoe-100M** (annchain-bench, `slurm/tahoe.sbatch`, December 2026; per-drug means, 8 CPUs per task,
plates on Lustre). Twelve of the fourteen plates, 87.9 million cells x 62,710 genes; plates 3 and 10 are left out
because reads of their stores hung on two Lustre storage targets.

  | form                                                       | wall time                                                 | peak memory per task |
  | ---------------------------------------------------------- | --------------------------------------------------------- | -------------------- |
  | pass 1, one task per plate, partial sums written (12)      | 4.8 to 12.0 min per plate, 12 min in all, 95 task-minutes | 4.0 to 5.1 GB        |
  | pass 2, the 12 partial stores merged                       | 10.6 s                                                    | 2.5 GB               |
  | plates 1, 2, 4: two passes, in parallel                    | 9.2 min (the slowest plate) + 4.3 s                       | 4.6 GB               |
  | plates 1, 2, 4: one process, nothing written but the means | 20.7 min                                                  | 4.6 GB               |

The two forms give the same means (same checksum). Memory per process is the same, a few GB for plates of 5 to 7
million cells (X alone would be about 50 GB in memory); the time difference is the parallel pass 1: 2.2x on three
plates, and about 8x on twelve (95 task-minutes against 12 minutes).

**By sorting** (annchain-bench, job 44210795). The benchmark builds a copy of X sorted by group with a two-pass
external merge sort on node-local disk:

1. `tahoe.py runs PLATE... RUNS` uses annbatch’s `DatasetCollection.add_adatas(groupby=...)` to cut the input
   into 8 GB runs and sort each run by the group column.
2. `tahoe.py mergeruns RUNS SORTED` walks the groups in order and writes 8 GB output batches. A batch needs
   at most one contiguous row range from each run. The merge reads ahead while the current batch is written
   and records each group’s global row interval in `group_index`.

The same two steps are wired together in annchain-bench’s `chains/tahoe_sort.yml`. `make_runs` writes a small
AnnData with the ordered run paths in `uns["run_locations"]`. `merge_runs` binds it with
`inputs: {run_manifest: {plan: make_runs}}` and reads the runs from those paths. It writes another AnnData with
the merged collection’s path in `uns["collection_path"]`. Run both plans where those paths are accessible,
for example in one Slurm allocation when using node-local scratch.

To run both plans on generated data, use `uv run python examples/out_of_core.py sort /tmp/annchain-sort-demo`
from the annchain-bench checkout. The command prints the merged collection’s path and reads back its group index.

Plates 1, 2 and 4 (20.5 million cells, X 67 GB on disk), 22 runs, 29 batches, one task of 8 CPUs:

  | grouping                                    | pass 1: sorted runs | pass 2: merge                      |
  | ------------------------------------------- | ------------------- | ---------------------------------- |
  | drug (the plates are already in drug order) | 27.7 min, 62.1 GB   | 17.4 min, 48.5 GB, 107 range reads |
  | 380 groups at random, the worst case        | 26.5 min, 57.9 GB   | 80.9 min, 48.2 GB, 638 range reads |

The three plates hold 281 stretches of cells with the same drug, so each output batch reads about four runs.
With random groups every batch reads every run (22 x 29 ranges). It reads the same bytes in six times as many
ranges and takes 4.7 times as long.

On 250,000 rows from plate 1 with 380 random groups, 9 runs and 12 batches (job 44215361), the merge went from
77.1 s to 31.6 s with the same 64-row chunks. Assembly went from 56.0 s to 6.1 s. The merge copies sparse segments
directly into the output CSR arrays and gathers observation rows after concatenating one span per run. With 1,024-row
chunks, the updated merge took 27.1 s. The timing comparison uses 256 MB runs and batches.

At full size the old merge lost its time the same way. Job 44215235 merged the random arm’s runs twice on one node.
Through zarr’s codec pipeline, assembly took 61 of the 69 minutes. Through zarrs it took 60 of 61 minutes, with the
reads and writes running behind it. zarrs cut the read threads’ time from 6.6 hours to 18 minutes and the writer’s from
66 to 8 minutes, but the wall time could not show this while assembly held the main thread. The updated merge, run as
the chain’s `merge_runs` (zarrs, job 44215417, on another node), merged the same 22 runs into 29 batches in 10.9
minutes: assembly 8.3 minutes, the writer 9.6 minutes, the read threads 19 minutes in all, with a peak of 44.7 GB. That
is faster than the old merge of the drug arm (17.4 min); the drug arm has not been rerun with the updated merge.

The sort uses about 60 GB of memory and holds two copies of X on local disk. Memory follows the run and batch
sizes (`SORT_RUN_SIZE`, `SORT_BATCH_SIZE`). The sorted collection stores each group’s rows in a contiguous range.

On one million Tahoe cells with random group labels (job 44227503), increasing the merge memory budget from
8 GiB to 48 GiB reduced the number of batches from 14 to 3 and the logical matrix reads from 126 to 27.
Merge time fell from 62.7 s to 31.8 s, and peak RSS rose from 4.9 GiB to 19.4 GiB. Both outputs had the
same group index. Most of the time saved came from waiting less for writes.

**Synthetic data** (1,000 genes, 5% non-zero, 50 groups, with a PCA; median of 3 warm runs on one node):

  | cells     | two plans, streaming | one plan, in memory |
  | --------- | -------------------- | ------------------- |
  | 200,000   | 4.6 s, 628 MB        | 6.1 s, 650 MB       |
  | 1,000,000 | 11.5 s, 955 MB       | 23.8 s, 1.7 GB      |

Here streaming is faster in one process too, because dask reads and sums chunks on several threads; it makes many more
file requests: at a million cells about 26,800 opens and 26,800 reads (a file open per chunk read) against about 470
and 440 for the plan that loads X once; at 20,000 cells, 1,300 opens against 460. A rerun on another node with open
counts (job 44194721) is slower throughout (28 s streaming against 40 s in memory at a million cells): compare forms
within one job, not across nodes. Raw results: annchain-bench’s `results/`.

## 5. Stack sparse plates out of core

Make one AnnData Zarr store from several plates with CSR `X` and the same ordered variable names.
From the annchain-bench checkout, run `uv run python examples/out_of_core.py concat /tmp/annchain-concat-demo`.

1. Read the input row pointers (`indptr`) in slices. Add the number of stored values in the preceding
   plates to each pointer and write the resulting pointers to the output.
2. Split the output's CSR values and column indices into Zarr chunks. Give each chunk to one worker.
   The worker reads the corresponding input slices and writes the complete output chunk. Several workers
   can copy at once, including chunks that span two plates.

The example preserves plate and row order. It reads `obs` and `var` into memory and copies the sparse matrix
directly through Zarr. The output holds `X`, concatenated `obs`, and the first plate’s `var` table.
