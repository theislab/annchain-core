# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog][],
and this project adheres to [Semantic Versioning][].

[keep a changelog]: https://keepachangelog.com/
[semantic versioning]: https://semver.org/

## [Unreleased]

### Added

- Steps that declare the fields they read and add, checked as a whole plan before anything runs. A step is a contract
  (`@annchain.step`, its body a docstring): data inputs are its annotated positional parameters, `reads` / `writes` /
  `outputs` its fields, `check` its parameter checks, `default` its default implementation. Step names are namespaced
  (`package:name`) and found through the `annchain.steps` entry points.
- Implementations (`@annchain.implementation(step, name=, accepts=, produces=)`) declare the forms they take and make
  per field (`annchain.types`: in-memory, dask and backed forms; `register_form` for more); a plan picks one with
  `impl:`. The planner checks every handoff, and the engine checks the values.
- Types are Python classes registered with `register_type(cls, name=, fields=)` (and the `annchain.types` entry
  points). `Fields` (`parse`, `fields`, `select`, `put`) is the only type protocol; a step gets only the fields it
  reads, arrays shared read-only. Fields are tuple paths and a prefix holds what is under it. Other classes are opaque,
  passed whole. Collections of a fielded type are registered explicitly with `Collection`.
- Load steps read `PathReference` inputs; their `stored=` hook gives their fields and forms at check time. Write steps
  take `Target` parameters: a target is written once, and a plan's targets are published together once every step has
  run. `annchain:open_zarr` opens a zarr group or array.
- Plans (`annchain.Plan`) and chains of plans linked by paths (`annchain.Chain`, `plans:` in a chain file); the whole
  chain is checked before any plan runs. Reruns and provenance are the workflow's (`annchain chain --plan` per task,
  `--input` / `--target` for staged files).
- The `annchain` command: `decl`, `check`, `chain` (from a file or inline) and `list`.
- AnnData is the separate `annchain-anndata` package: the `anndata:anndata` type and its fields (`anndata.acc` JSON
  lists), `anndata:load` (each field in memory, lazy or backed) and `anndata:write`, and the steps `select`, `sort`,
  `concat`, `materialize`, `add_materialized`, `add_split_labels`, `add_mask`, `add_normalized` and `add_pca`
  (scanpy), `add_zscore` (scikit-learn) and `add_whitening`. The core depends on neither anndata, pandas nor scanpy.
