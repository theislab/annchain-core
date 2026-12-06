# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog][],
and this project adheres to [Semantic Versioning][].

[keep a changelog]: https://keepachangelog.com/
[semantic versioning]: https://semver.org/

## [Unreleased]

### Added

- Steps that declare the fields they read and write (`@annchain.step` with the ports `AnnDataPort`, `DataFramePort` and `TypedPort`), the AnnData and DataFrame kinds, output stores
  and views, the planner and in-memory plans (`annchain.Plan`), the `annchain` command, and the built-in step
  `annchain:open_zarr`; step names are namespaced (`package:name`), like type IDs
- The AnnData steps (`annchain:select`, `annchain:sort`, `annchain:materialize`, `annchain:add_materialized`,
  `annchain:load_anndata`, `annchain:add_split_labels`, `annchain:add_mask`) and the scanpy-like ones
  (`scanpy:add_normalized`, `scanpy:add_pca`, `scanpy:add_zscore`, `scanpy:add_whitening`) are the separate
  `annchain-anndata` package, so the core depends on neither scanpy nor scikit-learn
- `write:` targets that name fields (`{path, fields}`); fields a plan adds that no target takes are intermediates
- Chains of plans (`annchain.Chain`, `plans:` in a chain file): a later plan reads `{plan: <name>}`, the object of that
  name an earlier plan wrote; the whole chain is checked before any plan runs
- Targets are written once: a plan with an existing target is refused before it runs; reruns are left to the
  workflow (Nextflow's `-resume` with one plan per task, `annchain chain --plan`)
- `annchain chain --plan` runs one plan; `--input` / `--write` replace that plan's, references staying references
- A name means one object: a step's new output takes a name no object has yet
- Implementations: a step's own implementation (named by the required `@step(..., impl=...)`) and named alternatives
  (`register_implementation`, `@implementation`) declare the forms they accept and produce per field (`annchain.types`:
  in-memory, Dask and backed forms); a plan picks one with `impl:` and otherwise runs the step's own, and the planner checks each handoff and picks one load per stored field. A field a reader declares no form
  for reaches it as it is. Reads use zarrs' codec pipeline.
- Typed objects (`TypedPort`) passed whole between steps, with forms registered by `register_type`, which
  may also register a writer (value to path); a path bound to a typed input is an `annchain:path-reference` that the
  step opens, with `annchain:open_zarr` for Zarr groups and arrays
- `load_anndata` reads selected fields of an AnnData path into memory, or leaves layers on disk with `impl: backed`;
  `add_materialized` adds an in-memory copy of a lazy or backed field for the readers that need one
- `add_pca` and `add_normalized` are scanpy's (`pca` with `covariance_eigh`, `normalize_total`, `log1p`), in memory
  and on dask alike; annchain depends on scanpy and dask.
- `add_zscore` is scikit-learn's `StandardScaler` (no `epsilon`; a constant column keeps a scale of 1).
