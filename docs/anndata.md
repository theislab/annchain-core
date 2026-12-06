# AnnData

`annchain.anndata` registers AnnData as the `anndata:anndata` type (and `anndata:list`, `anndata:dict` for
collections). A field is a JSON list: `[obsm, pca]`, `[layers, null]` for X, `[obsm]` for every obsm field. It adds
the steps that load, write and reshape AnnData:

- `anndata:load` and `anndata:write`, below;
- `anndata:select`: the rows or columns a boolean `mask` field or a `names` list picks, optionally renamed;
- `anndata:sort`: ordered by obs (or var) columns, ties in input order;
- `anndata:concat`: a dict of AnnData stacked along obs, a label column naming each row's member.

Analysis steps (`anndata:add_pca`, `anndata:add_split_labels` and others) are the
[annchain-extra](https://github.com/theislab/annchain-extra) package. It also adds `zarrs` implementations of
`anndata:load` and `anndata:write`, which read and write with the zarrs codec pipeline; with it installed, a plan names
the implementation of each load and write (`impl: anndata` or `impl: zarrs`).

## Load and write

- `anndata:load` reads a **base** (zarr or `.h5ad`) and the **stores** written for it, `[base, *stores]`, as one
  AnnData. `fields` (default: all) picks what is read. Each field is read into memory, or `lazy` (a dask array from
  `anndata.experimental.read_elem_lazy`), or `backed` (left on disk: a zarr array or a sparse dataset).

- The form follows from the field's encoding in the store, so the planner checks it against each reader before
  anything runs:

  | encoding   | in memory            | `lazy`                    | `backed`              |
  | ---------- | -------------------- | ------------------------- | --------------------- |
  | array      | `annchain:numpy`     | `annchain:dask-numpy`     | `annchain:zarr-array` |
  | csr_matrix | `annchain:scipy-csr` | `annchain:dask-scipy-csr` | `anndata:csr-dataset` |
  | csc_matrix | `annchain:scipy-csc` | `annchain:dask-scipy-csc` | `anndata:csc-dataset` |

- Only arrays of zarr stores can be lazy or backed: not `obs`, `var` or `uns` fields, and nothing of an `.h5ad` file.
  A field in both `lazy` and `backed`, or in either but not in `fields`, is refused.

- `anndata:write` writes the fields it reads, with the obs and var names, to a new zarr store. Its attrs record a hash
  of the obs and var names (`annchain: {base: ...}`), so a load combines it only with the base it was written for.
  A field may be in only one of a base's stores.
