# AnnData

The [annchain-extra](https://github.com/theislab/annchain-extra) package registers AnnData as the `anndata:anndata`
type (and `anndata:list`, `anndata:dict` for collections). A field is named by a JSON list: `[obsm, pca]`, `[layers, null]` for
X, `[obsm]` for every obsm field. It adds the steps that load, write and reshape AnnData:

- `anndata:load` and `anndata:write`, below;
- `anndata:select`: the rows or columns a boolean `mask` field or a `names` list picks, optionally renamed;
- `anndata:sort`: ordered by obs (or var) columns, ties in input order;
- `anndata:concat`: a dict of AnnData stacked along obs, a label column naming each row's member.

and analysis steps (`anndata:add_pca`, `anndata:add_split_labels` and others). `anndata:load` and `anndata:write`
read and write with zarrs’ codec pipeline. Every step’s parameters and defaults are listed in the
[annchain-extra README](https://github.com/theislab/annchain-extra#steps).

## Load and write

In these docs a **store** is always one written by `anndata:write`; any other AnnData file, zarr or `.h5ad`, is a
**base**. A written store holds the obs and var names, so it can also be read as a base.

- `anndata:load` reads a **base** (zarr or `.h5ad`) and the **stores** written for it, `[base, *stores]`, as one
  AnnData. Its `source` is an `AnnDataPaths`, which plain paths become; its handler lists each field's store and
  encoding from metadata, without reading obs or var names, and refuses a store of another shape than its base or a
  field in two stores. `fields` (default: all) picks what is read. Each field is read into memory, or `lazy` (a dask array from
  `anndata.experimental.read_elem_lazy`), or `backed` (left on disk: a zarr array or a sparse dataset).

- The form follows from the field's encoding in its file, so the planner checks it against each reader before
  anything runs:

  | encoding   | in memory            | `lazy`                    | `backed`              |
  | ---------- | -------------------- | ------------------------- | --------------------- |
  | array      | `annchain:numpy`     | `annchain:dask-numpy`     | `annchain:zarr-array` |
  | csr_matrix | `annchain:scipy-csr` | `annchain:dask-scipy-csr` | `anndata:csr-dataset` |
  | csc_matrix | `annchain:scipy-csc` | `annchain:dask-scipy-csc` | `anndata:csc-dataset` |

- Only arrays in zarr files can be lazy or backed: not `obs`, `var` or `uns` fields, and nothing of an `.h5ad` file.
  A field in both `lazy` and `backed`, or in either but not in `fields`, is refused.

- `anndata:write` writes the fields it reads, with the obs and var names, to a new zarr store. Its attrs record a hash
  of the obs and var names (`annchain: {base: ...}`), so a load combines it only with the base it was written for.
  A field may be in only one of a base's stores.
