# annchain: design

Status: agreed in discussion, December 2026. Implemented here: §2–§7 and §9 (plans, chains of plans, single steps on stores);
not yet: `concat`, shape checks, the Nextflow modules (§8, see the demo repository).

## 1. What it is

Steps on single-cell data that **declare what they read and write, and write only that, never into their inputs**,
chained into workflows that are checked as a whole before anything runs. One declaration serves Python (in memory or on
stores), the command line and Nextflow.

In scope: data to data. AnnData fields, new AnnData, DataFrames. Out of scope, as the project’s own commands reading
annchain outputs: **training** (writes model folders) and **plots and reports**.

## 2. Kinds

Two kinds of objects flow through a chain. There is no plugin mechanism for kinds; a third one is a change to annchain.

  | kind        | a field is                                                                          | on disk                                                                              |
  | ----------- | ----------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------ |
  | `anndata`   | `anndata.acc` JSON: `["obsm", "pca"]`, `["obs", "split"]`, `["layers", null]` for X | a base store plus output stores (zarr; a base may also be `.h5ad`)                   |
  | `dataframe` | a column: `["delta"]`                                                               | a zarr group in anndata’s dataframe encoding (`ad.io.write_elem`), the same as `obs` |

- **JSON lists are the only field notation**: in decorators, `chain.yml`, the command line (`--set out='[obsm, pca]'`),
  Nextflow params and stored attrs. In Python an `anndata.acc` reference (`A.obsm["pca"]`) is also accepted and becomes
  its list; a reference into an element (`A.obsm["pca"][:, 0]`) means the whole element. Strings like `"obsm.pca"` are
  refused.
- The planner lists fields from metadata only: store layout and `column-order` attrs for both kinds.

## 3. AnnData on disk: base, output stores, views

- A **base** is a store the chain reads and never writes.
- An **output store** is a small zarr AnnData holding the obs and var names and only the fields one step wrote. Its attrs
  record `{fields, base: <hash of obs and var names>, step}`: `step` is the resolved declaration (name, parameters,
  reads, writes) when one step wrote it, or `{plan: <the whole plan>}` when a plan did. It only combines with the
  base it was written for. A new base or DataFrame a plan writes records `{step: {plan: ...}}` the same way.
- A **view** is a base plus its output stores, read as one AnnData. In Nextflow it is the tuple `(meta, base, [stores])`.
- Bases and output stores are written once and never modified.
- **New-base operations** (`select`, `concat`, `materialize`, and steps whose output is a new AnnData such as a
  pseudobulk) write a new base; the view's output stores are folded into it.

## 4. Steps

```python
@step(
    "add_pca",
    inputs={"adata": anndata(reads=["use", "mask_var", "mask_obs"])},
    outputs={"adata": anndata(writes=["out", ["varm", "{out[1]}"], ["uns", "{out[1]}"]])},
)
def add_pca(adata, *, use, out, n_comps=50, mask_var=None, mask_obs=None): ...
```

- **Inputs are always named**; there is no single-input shorthand. The function's parameters before `*` are exactly the
  input names.
- **Outputs**: an output named like an input adds fields to that input (one output store per written input). Any other
  name is a new object: `anndata(fields=[...])` for a new base, `dataframe(columns=[...])` for a table.
- **An entry in `reads` / `writes` / `fields` / `columns`** is one of:
  - a parameter name, whose value is a field (`None` means none);
  - a template list whose strings are formatted with the parameters: `["varm", "{out[1]}"]`;
  - a callable taking the parameters and returning fields: `lambda p: [["obs", c] for c in p["group_by"]]`.
- **Parameters**: defaults come from the signature, unknown names are refused (typos fail), field-valued ones are
  converted to fields before formatting.
- **The engine** gives the function each input holding only its declared reads (shared, not copied, but read-only:
  a step changing what it reads in place fails), and afterwards refuses undeclared
  writes, missing writes, changed obs or var names and overwrites of existing fields.
- **Calling a step directly** on an in-memory AnnData works like scanpy (writes into the object), with the same checks.
- **Names are flat and say what kind of step it is**:
  - `add_*` only adds fields: `add_split_labels`, `add_mask`, `add_pca`, `add_zscore`, `add_whitening`,
    `add_normalized`;
  - plain verbs change rows or columns and make a new base: `select`, `concat`, `materialize`.
- **Registration**: `@step("name", ...)` registers by name; two packages registering one name is an error. Packages
  expose steps through the entry point group `annchain.steps`, so the command line and Nextflow find them by name.
  `annchain list` shows what is installed.

### Masks

Masks are boolean fields, one parameter per axis: `mask_var` (a `var` field, as in `scanpy.pp.pca`) and `mask_obs` (an
`obs` field). Labels become a mask through one generic step:

```yaml
- step: add_mask
  inputs: {adata: hid}
  use: [obs, split]
  values: [train, all]
  out: [obs, is_fit]
```

### Fitted steps

`add_pca`, `add_zscore` and `add_whitening` (and project steps like it) fit on the `mask_obs` rows only, apply to every
row, and keep what they fitted in `uns` under their `out` key: the mean, std, loadings or whitening matrix and its
inverse. That is what mapping predictions back needs (an inverse per step, see §10), and what a training command copies
into its model folder.

- `add_pca`: writes `out` (an `obsm` field), `["varm", out key]` (loadings, zero outside `mask_var`), `["uns", out key]`
  (mean, variance ratio).
- `add_zscore(use, out, mask_obs, epsilon)`: `(x - mean) / std` per column; `uns` holds mean and std.
- `add_whitening(use, out, method=zca|pca|cholesky, mask_obs, epsilon)`: `uns` holds method, mean, matrix, inverse.
- Applied to X they write a dense layer the size of X: fine for a few dozen markers; for scRNA apply them to a PCA.

## 5. Built-in steps

  | step                                     | does                                                                                                                                                                                                                                                                                              |
  | ---------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
  | `add_split_labels`                       | train / val / test / all / none per row into an obs column; whole groups (`group_by`, explicit `test`/`val` lists or fractions), random rows without `group_by`; rows matching `shared` get `all`. Fractions draw from one store’s groups: for a split shared by several stores, name the groups. |
  | `add_mask`                               | a boolean obs or var field from a column and a list of values                                                                                                                                                                                                                                     |
  | `add_normalized`                         | total-count normalisation and optional log1p (`target_sum`, `log1p`)                                                                                                                                                                                                                              |
  | `add_pca`, `add_zscore`, `add_whitening` | fitted on `mask_obs`, see §4                                                                                                                                                                                                                                                                      |
  | `select`                                 | a new base with the rows or columns a boolean `mask` or a `names` list picks; `names` also sets the order, so inputs selected with one list align; optional `rename` (applied after selecting; keys must be selected, new names unique)                                                           |
  | `concat`                                 | a new base stacking inputs along obs (`anndata.concat`), with a label column for the source; var names and order must match unless `join: inner`                                                                                                                                                  |
  | `materialize`                            | a base and its output stores as one plain zarr AnnData                                                                                                                                                                                                                                            |
  | `write`                                  | (chain ending) one output store per input with the chain’s new fields                                                                                                                                                                                                                             |

Which vars to select, in what order and under what names (common genes, renamed markers, orthologs, curated panels) is
the project’s choice, computed from var names in its own code and passed to `select`. annchain has no “common genes”
step.

## 6. Chains and the planner

A chain is data:

```yaml
inputs:
  hid: data/hid.zarr
steps:
  - step: add_split_labels
    inputs: {adata: hid}
    group_by: [donor]
    shared: {condition: control}
    out: [obs, split]
  - step: add_mask
    inputs: {adata: hid}
    use: [obs, split]
    values: [train, all]
    out: [obs, is_fit]
  - step: add_pca
    inputs: {adata: hid}
    use: [layers, null]
    mask_obs: [obs, is_fit]
    out: [obsm, pca]
    n_comps: 30
write:
  hid: prep/hid.prep.zarr
```

**The planner** checks a chain before anything runs, from metadata and declarations only (step functions must be
importable; no data is read):

- every read is provided by an input or an earlier step, on the right input;
- no field is written twice or overwrites an input's field;
- unknown parameters, wrong-axis masks;
- declared shapes agree (e.g. `n_comps`, widths of `use` and `out`);
- a step's new output takes a name no object has yet; `select` / `sort` make new objects, the input stays as it was;
- write targets: named fields made by the plan, each in one target, no path repeated or already there (unless the plan
  is done; see resume below).

It reports every problem at once and returns the resolved plan: steps with resolved fields, output names, final fields
per object. It does not execute, schedule, or choose steps or their order.

**Three ways to write a chain, all producing the same plan**:

- `chain.yml`;
- inline: `annchain chain --input hid=data/hid.zarr then add_split_labels adata=hid ... then add_pca ...`
  (separator undecided, §10);
- Python: `annchain.Plan(inputs={...}, steps=[annchain.PlanStep("add_pca", inputs={"adata": "hid"}, ...)], write={...})`.

**Ways to run it**:

- **in memory, one process** (`Plan.run`, `annchain chain`): each input read once (only the fields its steps read),
  every step on the in-memory objects, only `write:` goes to disk. Inputs may be AnnData objects or paths; in-memory
  inputs are written into, as a direct call writes into its AnnData.
- **plan by plan through stores** (a chain of several plans, below): each plan in memory, data passed between plans
  through what they write. Each plan can be its own process, so memory is freed between them.
- **one step at a time** (`annchain run`, `run_step`): the plumbing a workflow task calls.
- **Nextflow**, §8.

### Writes name fields

`write:` takes, per object, a path or `{path, fields}`, or a list of them:

```yaml
write:
  cells:
    - {path: out/labels.zarr, fields: [[obs, split]]}
    - {path: out/pca.zarr, fields: [[obsm, pca], [varm, pca], [uns, pca]]}
    - out/rest.zarr            # every other field the plan added (at most one such target)
```

- For an AnnData input, each target is an output store with its fields. Fields the plan added that no target takes
  are **intermediates**: used in memory, never written.
- A new AnnData (from `select`, `sort`, `materialize`) or a DataFrame is written whole, to one path without fields.
- The planner checks that each named field is made by the plan, goes to one target only, and that no path repeats.

### A name means one object

- A step's new output takes a name no object has yet (`outputs: {selected: shared_cells}`); it cannot rebind an
  existing name.
- Across plans, a later plan refers to an earlier plan's object by the same name, `{plan: prep}`, and cannot make an
  object of a name an earlier plan has.

### Chains of plans

```yaml
plans:
  prep:
    inputs: {cells: data/a.zarr}
    steps: [...]                      # split labels, mask, PCA
    write: {cells: [{path: out/prep.zarr, fields: [[obs, split], [obs, is_fit], [obsm, pca]]}]}
  graphs:
    inputs: {cells: {plan: prep}}     # = [data/a.zarr, out/prep.zarr]
    steps: [...]                      # neighbors, UMAP
    write: {cells: out/graphs.zarr}
```

- `{plan: prep}` is prep's object of the same name, after prep: `[base, *stores, *prep's stores]` for an input on
  disk, or the path a new object is written whole to. It resolves recursively, from the plans alone.
- **The whole chain is checked before any plan runs.** A later plan's reads are checked against what the earlier plans
  will write, from their declarations, not from stores that don't exist yet; reading an earlier plan's intermediate is
  an error.
- **Resume is per plan.** A plan whose targets all exist and record this same plan, run on the same inputs, is done
  and skipped. "The same inputs" is what each input store records wrote it (so a change upstream reaches every plan
  after it) and, for a base, its obs and var names (a base is never rewritten in place, §3). Targets from anything
  else, from this plan on other inputs, or only some of a plan's targets, are an error (outputs are written once).
- `annchain check` checks the whole chain; `--plan NAME` checks that plan alone, its references read from where the
  earlier plans wrote them (or where they were staged), and says which earlier plan has not run.
- A file with `inputs, steps, write` at the top is a chain of one plan, named `main`.
- `annchain chain -f chain.yml --plan graphs` runs one plan, e.g. as one workflow task; `--input` (a path, or `[base,
  store, ...]`) and `--write` (a path keeping the target's fields, or a list of `{path, fields}`) replace that plan's,
  for the files a workflow engine staged. An input that refers to an earlier plan stays a reference, found where it
  was staged.

## 7. Command line and Python

```text
annchain run STEP --input NAME BASE [STORE ...] ... -o NAME=OUT.zarr --set KEY=VALUE ...   one step (plumbing)
annchain decl STEP --set KEY=VALUE ...      what a step reads and writes, as JSON
annchain check chain.yml                    the planner
annchain chain -f chain.yml [--plan NAME]   run a chain, plan by plan (or one plan); each plan in memory
annchain fields BASE [STORE ...]            what a view holds and where
annchain list                               installed steps
```

`--set` values are YAML, so fields are lists and parameters keep their types. There is no discovery of output stores
from a working directory: every file a step reads is named in its command or its chain.

```python
import annchain

annchain.steps.add_pca(adata, use=["layers", None], out=["obsm", "pca"])  # in memory, checked
plan = annchain.Plan.load("chain.yml")
plan.check()
plan.run()
adata = annchain.open_view(base, stores, *refs, uns_keys=[...])  # for training code, see §9
```

## 8. Nextflow

A project pipeline:

```text
CHECK     annchain check chain.yml              in the driver, before any task is submitted
PREP      annchain chain -f chain.yml --plan P  one task per plan (per dataset or prep variant)
FIT       <project train command> views=...     one task per spec and seed
PREDICT / EVALUATE (annchain chains of project steps) / COLLECT / REPORT
```

- **One task per plan**: the data is read once and the plan's steps run in memory. Nextflow parallelises over
  datasets, prep variants and seeds; the cache covers the whole plan. Split a chain into more plans for different
  resources or environments, when a step is too expensive to rerun, or to free memory between parts.
- **Data passing**: a view is `(meta, base, [stores])`. Tasks stage the base and stores as symlinks; only small output
  stores are written. Bases are never copied. Needs a filesystem every task sees (Lustre).
- **Checks**: whole-chain in the driver (needs the chain as data); each run also re-checks its own step when it executes,
  in case data changed after planning.
- **Caching**: bases and output stores are immutable, so Nextflow's default cache keys are safe; no content hashing of
  large zarr stores.
- **Environments**: annchain's dependencies stay light (anndata, zarr, numpy, pandas, pyyaml, h5py) so it installs in
  every model's environment; a plan whose steps need another environment (e.g. scConcept's pinned torch) runs there.
- Generating the Nextflow workflow from `chain.yml` (as Viash generates modules from a config) is worth it only once
  chains have many plans; until then one generic `ANNCHAIN_CHAIN` process, given `--plan`, covers prep.

## 9. Projects

- **Project steps** are ordinary `@step` functions in the project's package, exposed through `annchain.steps` entry
  points and used in chains by name. They are checked like built-ins.
- **`preprocess.py` generates the chain**: it computes the project's choices from metadata (var names to select and
  rename, condition vocabularies, groups to hold out) and writes `chain.yml` with every value resolved. It takes the input
  paths and the output path from the user; running is always annchain's job. The written chain records exactly how the
  data was prepared and reruns without the project's code.
- **Training commands** read views with `annchain.open_view(base, stores, *refs, uns_keys=...)`: the same call as
  `boundannbatch.open_adata`, reading across a base and its output stores, arrays left on disk for streaming.
- **Notebook steps**: `@step` in a notebook works for in-memory and Python runs. Exporting a chain that uses a step
  defined in `__main__` is flagged: it cannot rerun outside that session.
- **Tutorial shape**: `python -m <project>.preprocess ... -o chains/prep.yml` → `annchain chain -f chains/prep.yml` →
  `<project>-train ...` → `annchain chain -f chains/eval.yml` → `python -m <project>.report`.

### CITESeq-Imputation (flow-cytometry panels)

Covered by built-ins: `select` with the project’s marker list and renames (`CD41a → CD41`, `EPCR → CD201`),
`add_split_labels`, `add_mask`, `add_pca` / `add_zscore` / `add_whitening`. No project steps are needed for prep.

### cf-train (drug9, finetuning)

Project steps, replacing scripts that write into stores or produce `.npz` files:

- `add_condition_codes(adata; line, pert, is_control, lines, perts, out)`: `[obsm, out]` = `[line code, pert code,
  is_control]` per cell, `[uns, out]` = the vocabularies. Replaces `write_pbcond.py` and `obsm/_pbcond`. The
  vocabularies are parameters computed by `preprocess.py`, so every store and the targets share one coding; this
  replaces the vocabulary-hash check.
- `pseudobulk_deltas(adata; use, line, pert, is_control, mask_obs)`: a new AnnData, one row per (line, perturbation): X
  is the delta to the same line's control mean, `layers["ctrl_mean"]` that mean. Uses `scanpy.get.aggregate`. Replaces
  `build_delta_targets.py` and its `.npz` (`cond_key`, `line_key`, `delta`, `ctrl_mean`). `mask_obs` keeps held-out
  cells out of the targets.
- `hvg_per_group(adata; use, group, n_top, mask_obs)`: a dataframe, one row per (group, gene) with rank and whether the
  group measures it. Replaces the `recon_hvg_idx` `.npz` (`idx`, `names`, `measured`).
- `score_conditions(pred, truth; ...)`: a dataframe of metrics per condition, for `score`, `heldout` and `bench`.
- Reconstruction targets are the built-in `add_normalized` (`target_sum: 10000`, `log1p: true`), replacing the
  in-store obsm key and `_check_targets`.

Finetuning (the `X_state` head, scConcept) and decoder training stay training commands that write model folders.
Embedding cells with a trained encoder returns to annchain as `add_embedding` (§10).

## 10. Contracts and how they are checked

The planner’s contract is checked three ways, from the most abstract to the code itself.

**A proof** (`spec/Annchain.lean`, Lean 4 without Mathlib, toolchain pinned in `spec/lean-toolchain`, checked by the
`spec` CI job). One object; fields are opaque ids; a step reads and writes declared fields and computes the values in
any way. Proved, on Lean’s standard axioms only:

- `check_iff_exec`: the planner (`check`, on field sets alone) refuses exactly what execution (`exec`, on data, each
  step checked as it runs) refuses, and predicts exactly the fields execution leaves.
- `exec_keeps_base`: execution never changes a value that was there.
- `seen_is_stored`, `later_plan`: for any write targets (named, one catch-all, or both), what the planner says a plan
  wrote is what its run stores, and a later plan checked against that gets execution's verdict on what is on disk.
- `unprovided_is_refused`: a read that neither the start nor any step provides is refused, at any step; in
  particular a later plan's read of an intermediate the earlier one did not write.

**Properties of the code** (`tests/test_properties.py`, Hypothesis). Random chains of toy steps with faults (a read
nothing provides, an overwrite) at any step, and random write targets; the oracle is eager execution, each step
called directly. Checked:

- the planner's verdict is execution's; a refused plan raises and writes nothing; an accepted one leaves exactly
  execution's fields, the base byte for byte unchanged, and a second run does nothing;
- each target holds exactly its fields, and the fields no target takes stay intermediate;
- a later plan gets eager execution's verdict and fields on what the earlier plan wrote, including when any of its
  steps reads an unwritten intermediate;
- a later plan is not skipped when the earlier plan changed and was run again.

Five bugs planted in `_plan.py` (fingerprints ignoring the store, a catch-all target invisible to later plans, a
catch-all also writing the named fields, later plans seeing intermediates, a chain run before being checked whole)
each fail a property: `pytest --hypothesis-profile=mutation tests/test_properties.py` (the profile skips shrinking;
the first failure is enough).

**Examples** (the other tests): every error message, every step’s values, the command line, and the run-time
enforcement the model takes for granted: a step gets only the fields it declared, read-only, and a step that writes
more or fewer fields than it declared is refused.

The model and the code are tied by the same invariants appearing in both; the Python is not derived from the Lean.
Not covered by the proof or the properties:

- several objects: one object per name, new bases (`select`, `materialize`), several inputs per step;
- kinds and values: a mask must be boolean, parameter checks, obs and var alignment (the base hash); example tests
  only;
- resume: the input fingerprints are checked by the properties, not the proof;
- a run that dies while writing: a store records what wrote it last, so a half-written store is refused rather than
  taken as done, and must be removed by hand; not tested.

## 11. Open

- **Separator** for inline chains: `!` (the gst-launch / GDAL precedent) needs quoting in interactive shells; `then` or
  `--` do not.
- **Inverse transforms**: an `inverse=` function per fitted step, or `annchain.invert(chain, field)`, to map predictions
  back through whitening, z-score and PCA.
- **File-valued parameters** (a model folder, a gene-mapping table): declared in the decorator so the planner checks they
  exist and Nextflow stages and caches them. Needed for `add_embedding`.
- **`add_embedding`**: apply a model folder (found by its `config.json` type through modelbinder's registry) to write
  `[obsm, out]`. Needs an `embed` contract for encoder model types and modelbinder's artifact slot (scConcept's
  gene mappings, panels and config; a head's standardisation).
- **Resource and environment labels** per plan (`gpu`, `env=concept`) for Nextflow.
- **Value checks before running**: e.g. `add_mask` values among a column's categories. A step's `check` hook already
  validates parameters without data; checking values needs the categories, read from the store.
- **Column-level reads** (`["layers", null, null, "CD3"]`): the field lists already carry them; nothing uses them yet.
- **Out of core**: steps read their declared fields into memory. Streaming steps (a chunked PCA, as cf-train's
  `pca.py`) are needed for Tahoe-sized data.
- **Virtual composition** (a base plus output stores as one kerchunk reference, from anndata-virtual-steps) is an
  optional reader on top of this engine, not part of it.
- **Several inputs in one Nextflow task**: views joined by key before a multi-input plan.

## 12. What it replaces

- `clibinder-split` and split files: `add_split_labels` writes the labels; there is no separate split format.
- anndata-virtual-steps' `anndata-fields`: this is its engine, with declarations moved from Nextflow `meta.yml` onto the
  Python function.
- In-place writes into data stores (flowrun's `write_obs_column` / `write_preprocessing`, cf-train's `write_pbcond.py`
  and in-store PCA): output stores instead.
- A generic `fit()` inside model libraries: libraries keep building blocks (sckitflow's trainer helpers); each project's
  training command composes them and reads views.
