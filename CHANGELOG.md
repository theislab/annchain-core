# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog][],
and this project adheres to [Semantic Versioning][].

[keep a changelog]: https://keepachangelog.com/
[semantic versioning]: https://semver.org/

## [Unreleased]

### Added

- Steps that declare the fields they read and write (`@annchained.step`), the AnnData and DataFrame kinds, output stores
  and views, the planner and in-memory plans (`annchained.Plan`), the `annchained` command, and the built-in steps
  `add_split_labels`, `add_mask`, `add_normalized`, `add_pca`, `add_zscore`, `add_whitening`, `select`, `sort`,
  `materialize`
- `write:` targets that name fields (`{path, fields}`); fields a plan adds that no target takes are intermediates
- Chains of plans (`annchained.Chain`, `plans:` in a chain file): a later plan reads `{plan: <name>}`, the object of that
  name an earlier plan wrote; the whole chain is checked before any plan runs
- Resume: a plan whose outputs exist and record that plan, run on the same inputs, is skipped
- `annchained chain --plan` runs one plan; `--input` / `--write` replace that plan's, references staying references
- A name means one object: a step's new output takes a name no object has yet
- Streaming steps: `anndata(reads=..., backed=True)` hands a step arrays still on disk, as dask arrays from anndata's
  lazy reader; a field only such steps read is never loaded. Reads use zarrs' codec pipeline.
- `add_pca` and `add_normalized` are scanpy's (`pca` with `covariance_eigh`, `normalize_total`, `log1p`), in memory
  and on dask alike; annchained depends on scanpy and dask.
- `add_zscore` is scikit-learn's `StandardScaler` (no `epsilon`; a constant column keeps a scale of 1).
