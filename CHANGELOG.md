# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog][],
and this project adheres to [Semantic Versioning][].

[keep a changelog]: https://keepachangelog.com/
[semantic versioning]: https://semver.org/

## [Unreleased]

## [0.11.0] - 2026-12-20

### Added

- Plans and chains accept an optional `preflight` callback on `check` and `run`. It receives a plan and
  its bound steps before execution.

### Fixed

- A list parameter selecting every field now preserves checks for explicit reads on the same input.
- Chains keep the targets resolved during planning even if an earlier plan replaces a directory containing a symlink.

## [0.10.0] - 2026-12-20

### Changed

- **Breaking:** `fields(value)` now lists field paths. Both generic handler protocols require private
  in-memory selections. Paths still pass through.
- A step may add, remove or replace fields locally. The engine checks its returned writes and outputs.
  Step authors must leave borrowed data unchanged.
- Two outputs of the same step may share data, but each in-memory fielded output needs its own container.

### Fixed

- When a step writes a target and returns new fields, chain checks now use the fields read by the
  step to infer the target’s contents ([#76](https://github.com/theislab/annchain-core/pull/76)).

## [0.9.2] - 2026-12-20

### Changed

- The specification no longer prescribes `add_*` names for steps that only add fields. The examples drop the prefix
  (`example:ratio`) and the documentation uses annchain 0.11's step names, such as `scanpy:pca`
  ([#73](https://github.com/theislab/annchain-core/pull/73)).
- The README describes the engine, with an example that uses it alone
  ([#72](https://github.com/theislab/annchain-core/pull/72)).

## [0.9.1] - 2026-12-19

### Changed

- The documentation uses annchain 0.10's step names and imports
  ([#70](https://github.com/theislab/annchain-core/pull/70)), and separates the specification from workflow guidance
  and open design questions ([#69](https://github.com/theislab/annchain-core/pull/69)).

## [0.9.0] - 2026-12-19

### Changed

- Writes stay local to a run. Plans drop intermediate fields after their last use. A returned fielded input
  has a separate container, even when all fields are kept. Its storage can still be shared.
- Steps return declared writes, for example `{"out": value}`. The engine checks and adds them. A step declaring
  both writes and outputs returns `(writes, outputs)`, including `({}, model)` when no field is selected.
- Writable handlers must preserve selected values and isolate field additions from the original container.
  They can provide `project` for plan state and results when these need different handling from step inputs.

### Removed

- Direct calls to registered steps. Run even a single step in a `Plan`. To keep additions to an input named
  `cells`, use `returns={"cells": None}` and read `plan.run()["cells"]`. Without `returns` the result is `{}`.

## [0.8.0] - 2026-12-19

### Removed

- The `annchain` command (`list`, `bind`, `check`, `chain`): it is in the annchain package now
  ([theislab/annchain#28](https://github.com/theislab/annchain/pull/28)), on this engine's public API.

## [0.7.0] - 2026-12-18

### Changed

- The engine's import name is `annchain_core`, matching its package and repository (breaking): `import annchain_core`,
  `from annchain_core.fields import SameFieldsAs`, and `"annchain_core.sphinxext"` in a Sphinx `conf.py`. `import
  annchain` is now the `annchain` package, AnnData's steps, which re-exports the engine's API, so `annchain.Plan` and
  `from annchain import step` keep working with it installed. Entry point groups (`annchain.steps`,
  `annchain.types`), step names, plan files and the `annchain` command are unchanged.

## [0.6.0] - 2026-12-18

### Added

- `annchain.sphinxext`: an `autostep` directive and an `annchain-step` role that document a step with the fields it
  reads, writes and makes, as its body indexes them; see "Documenting a step".

### Changed

- The engine is published as `annchain-core`, from theislab/annchain-core. `annchain` on PyPI is now the AnnData
  package (formerly `annchain-anndata`), which installs it: `pip install annchain` gives both. Code is unchanged:
  `import annchain` is the engine. Upgrade from `annchain` 0.5 in a fresh environment, or `pip uninstall annchain`
  first; pip may otherwise remove the engine's files while it removes the old `annchain`.

- Specification §4.9: a step documents the representations it takes or refuses and the dtypes it writes, not its
  cost.

## [0.5.0] - 2026-12-17

### Added

- A field handler may give steps field objects instead of tuple paths: its `parse` returns them, `field_types` names
  their classes and `path(field)` gives a field's tuple path, which the engine keeps using. A step annotates a field
  parameter with those classes, alone, `| None` or `list[...]`, and such a parameter is a field parameter whether or
  not `reads` or `writes` names it. Templates such as `["varm", "{out[1]}"]`, `SameFieldsAs(drop=...)`, `bind()` and
  plan files use the paths, so a plan given a field object in Python writes it as a list.

### Changed

- The specification is reorganised by reader: an overview, terms in the order they build on each other, then plans
  and chains, steps, types, and what the planner and engine check. Its sections are renumbered. It drops the backends
  section and inverse transforms from its open questions, and says that a type's handler may convert what it selects
  or puts, which the type should document. Version 0.9 adds field objects (§4.4, §5.2).

### Removed

- `annchain.fields.Field`, a name for `tuple` (breaking): annotate a field parameter with its type's field classes, or
  `tuple` for a type whose fields are tuple paths.

## [0.4.0] - 2026-12-17

### Changed

- `Plan.run()` returns the objects the plan's new `returns` names, and nothing (`{}`) without it; it no longer
  returns the last step's new outputs. A direct call of a step returns its new outputs as before. See spec §8.1.

## [0.3.0] - 2026-12-16

### Changed

- `annchain.fields.same_fields_as` is renamed `SameFieldsAs`, as a class. A plan file still writes it as
  `{same_fields_as: input}`.

- `ALL_FIELDS` and the empty field `()` are gone. A step reads an input whole with `@step(reads_all=("adata",))`
  (fields it names in `reads` must still be there), or by leaving it out of `reads`; a new output whose fields are
  known once the step runs is its class alone (`outputs={"adata": ad.AnnData}`). `[]` as a field is refused; every
  field is `None`, for a parameter annotated `list[Field] | None`, and a handler's `select` gets `None` for it.
  `Step.bind` shows a whole read as `null`.

- A data input annotated `dict[str, T]` takes several objects of type `T`: a plan binds it to `{member: object}`, also
  in YAML, and a direct call takes a dict. `CollectionHandler`, `*` and the `holds` handler hook are gone; nothing is
  registered for a collection, and there is no list form. Errors name a member as `parts[plate1]`.

- A plan with a step defined in `__main__` can be written; checking it elsewhere refuses a step it cannot find, and
  says how a step is found.

- `validate_params` takes the parameters it names as keywords, as the step does (`def _check(out: Field)`), instead
  of one dict; a name that is not a parameter is refused when the step is declared.

- A `list[Field]` parameter that is `None` names every field (`[]` names none).

- `SameFieldsAs(input, drop=param)`: a new output of the fields read, without those a `list[Field]` parameter names.

- A step's body is the code that runs: `@annchain.step` no longer takes `default=`, and a step has no named
  implementations. `Step.bind(params)`, `BoundStepJSON`, plan files and `annchain bind` / `check` have no `impl`.

- The planner checks fields and parameters only. A step that takes only some representations of a field (in memory,
  lazy, backed) checks them at the start of its body. Field checks are unchanged.

- The core no longer depends on numpy or fast-array-utils.

### Removed

- Forms: `register_form`, the built-in `annchain:*` forms, and the planner's tracking of forms from step to step.
- `@annchain.implementation`, `accepts` and `produces`. The typed implementations guide is now `docs/checks.md`.

### Fixed

- A field a step writes or outputs may be a prefix: a later read under it is no longer refused by the planner.
- In a chain, a load of a target an earlier plan overwrites sees what that plan writes, not the file there now.
- One in-memory value given as two plan inputs is refused; the planner tracked each name apart, so a write through
  one name went unseen through the other.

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
