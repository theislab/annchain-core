# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog][],
and this project adheres to [Semantic Versioning][].

[keep a changelog]: https://keepachangelog.com/
[semantic versioning]: https://semver.org/

## [Unreleased]

### Changed

- A step's body is the code that runs: `@annchain.step` no longer takes `default=`, and a step has no named
  implementations. `Step.bind(params)`, `BoundStepJSON`, plan files and `annchain bind` / `check` have no `impl`.
- A step MAY give `check(params, inputs)`: it gets the elements of the fields the step reads and raises to refuse
  them. The planner calls it with the elements it has (in-memory inputs, file metadata; `None` for what earlier
  steps make) and reports what it raises as a problem of that step; the engine calls it again on the values before
  the step runs. Field checks are unchanged.
- The core no longer depends on numpy or fast-array-utils.

### Removed

- Forms: `register_form`, the built-in `annchain:*` forms, and the planner's tracking of forms from step to step. A
  plugin MAY define its own helpers for its steps' checks.
- `@annchain.implementation`, `accepts` and `produces`. The typed implementations guide is now `docs/checks.md`.

## [0.2.0] - 2026-12-10

### Added

- Steps that declare the fields they read and add, checked as a whole plan before anything runs. A step is a contract
  (`@annchain.step`, its body a docstring): data inputs are its annotated positional parameters, `reads` / `writes` /
  `outputs` its fields, `validate_params` its parameter checks. Step names are namespaced (`package:name`) and found
  through the `annchain.steps` entry points: `get_step(name)` loads one, `installed_steps()` lists them, and
  `Step.bind(params)` shows what a step reads and writes with those parameters, as a `BoundStepJSON`.
- Implementations (`@annchain.implementation(step, name=, accepts=, produces=)`) declare the forms they take and make
  per field (`annchain:*` in-memory, dask and backed forms; `register_form` for more); a plan picks one with
  `impl:`. The planner checks every handoff, and the engine checks the values.
- Types are Python classes registered with `register_type(cls, name=, handler=)` (and the `annchain.types` entry
  points). `annchain.fields.FieldHandler` (`parse`, `fields`, `select`, `put`) is the only type protocol; a step gets
  only the fields it reads, arrays shared read-only. Fields are tuple paths and a prefix holds what is under it. Other
  classes are opaque, passed whole. Collections of a fielded type are registered explicitly with `CollectionHandler`.
- Load steps read `InputPaths` inputs. A path type, an `InputPaths` subclass registered with a field handler, lists
  the fields its files hold from metadata, so a load is checked like any other step. Write steps take `OutputPath`
  parameters: a target is written once, unless marked `overwrite` (`{path:, overwrite: true}` in a plan file,
  `OutputPath(path, overwrite=True)`), which removes it just before its step runs. A failed run leaves what it wrote,
  and the next run refuses it until it is removed; failure and reruns are the workflow engine's.
- Plans (`annchain.Plan`) and chains of plans linked by paths (`annchain.Chain`, `plans:` in a chain file); the whole
  chain is checked before any plan runs; `check()` returns what each step reads and writes. A step in Python is
  `PlanStep(step, inputs=, outputs=, impl=, params=)`. Reruns and provenance are the workflow's (`annchain chain
  --plan` per task, `--input` / `--target` for staged files).
- The `annchain` command: `bind`, `check`, `chain` (from a file or inline) and `list`. It uses only the public API.
- AnnData support is the separate `annchain-extra` package: the `anndata:anndata` type, `anndata:load`,
  `anndata:write` and the AnnData steps listed in its README. The core depends on fast-array-utils, numpy,
  pyyaml and session-info2, not on anndata, pandas or scanpy.
