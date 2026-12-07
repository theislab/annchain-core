# annchain: design

Status: implemented: §2–§7 (types, steps, plans, chains), collections and AnnData. Not yet: shape checks and the
Nextflow modules (§8).

What must hold (data passing, forms, conversions, implementations) is in the [specification](spec.md); this document
explains the design.

## 1. What it is

Steps on data that **declare what they read and add, and add only that, never changing what they read**, chained into
workflows that are checked as a whole before anything runs. One declaration serves Python (in memory), the command line
and Nextflow.

In scope: data to data, through registered types (AnnData and its steps are the `annchain-extra` plugin). Out of scope, as the project’s own commands reading annchain outputs: **training** (writes model folders) and
**plots and reports**.

## 2. Types, fields and forms

- **A type is a Python class.** `register_type(ad.AnnData, name="anndata:anndata", handler=AnnDataFieldHandler())` names one
  and gives the `FieldHandler` that makes it a type of fields. Any other class is **opaque**: checked with `isinstance` and
  passed whole. Plugins register types through the `annchain.types` entry points.
- **`FieldHandler` is the type protocol, and has no I/O**: `parse` (a field from the type's notation), `fields` (every
  field of a value and its element), `select` (a new value holding only some fields, arrays shared but read-only),
  `put` (add one). A `ReadOnlyFieldHandler` has all but `put`: no step writes to its type, such as a path type.
  Loading and writing are steps (§3).
- **A field is a tuple path**: `("obsm", "pca")`, `("layers", None)` for X. A prefix holds every field under it
  (`("obsm",)`), and `ALL_FIELDS`, the empty path, is the whole value. Each type parses its own notation; AnnData's is
  a JSON list, in decorators, `chain.yml`, the command line (`--set out='[obsm, pca]'`) and Nextflow
  params, and in Python as a list or tuple. Strings like `"obsm.pca"` and `anndata.acc` references are refused.
- **A form** is a namespaced ID with a predicate on a value: `annchain:scipy-csr`, `annchain:dask-numpy`,
  `anndata:csr-dataset`. Implementations declare the forms they accept and produce per field; the planner checks every
  handoff (a field one step makes and a later step reads) and the engine checks the values.
- **Collections are registered explicitly**: `register_type(dict[str, ad.AnnData], name="anndata:dict",
  handler=CollectionHandler(dict, ad.AnnData))`. A field of a collection is the member then the member's field; a field
  declared on the collection (`[obsm, pca]`) is that field of every member, and a missing one names the member. A step
  on one AnnData does not take a collection: running a step once per member (a scatter) is the workflow's job.
  Unregistered generics are opaque.
- **DataFrame is opaque** for now: no column fields, no writer.

## 3. Data on disk: load and write steps

- Data enters a plan through a **load step**, a step reading a **path type**: an `InputPaths` subclass registered
  with a field handler that lists, from metadata only, the fields the files hold and how each is stored. The planner
  checks reads of files as it checks reads of an in-memory value, before anything is read, and the load's `produces`
  maps how a field is stored to the form it is read in.
- Data leaves through a **write step**: a step with a parameter annotated `OutputPath`. The engine refuses a target that
  exists, gives the step a staged path next to it, and publishes every target of the plan together once all its steps
  have run; a failure leaves none.
- AnnData's load and write (a base and its stores, lazy and backed fields): see [annchain-extra](https://github.com/theislab/annchain-extra#bases-and-stores).

## 4. Steps

```python
@step(
    "anndata:add_pca",
    default="scanpy",
    reads={"adata": ["use", "mask_var", "mask_obs"]},
    writes={"adata": ["out", ["varm", "{out[1]}"], ["uns", "{out[1]}"]]},
    validate_params=_check_masks,
)
def add_pca(adata: ad.AnnData, *, use: Field, out: Field, n_comps: int = 50, mask_var=None, mask_obs=None):
    """Fit PCA on selected rows and project all rows."""


@implementation(
    add_pca,
    name="scanpy",
    accepts={"adata": {"use": ("annchain:numpy", "annchain:scipy-csr", "annchain:dask-scipy-csr")}},
    produces={"adata": {"out": "annchain:numpy"}},
)
def _add_pca(adata, *, use, out, n_comps, mask_var, mask_obs): ...
```

- **A step is a contract**: its body is only a docstring. Its positional parameters are its data inputs, typed by their
  annotations (evaluated when the step is first checked); its keyword-only parameters are its
  parameters.
- **`reads` / `writes`** list per input the fields it reads and adds; **`outputs`** are new objects: a class, `(class,
  fields)`, or `same_fields_as(input)`. An entry is a parameter name (its value a field, `None` for none, or several for
  a parameter annotated `list[Field]`), a template list formatted with the parameters (`["varm", "{out[1]}"]`), or
  `ALL_FIELDS`; never a callable, so every field a step touches follows from its parameters as written.
- **Parameters**: defaults come from the signature, unknown names are refused, field-valued ones are parsed by the
  input's type before formatting: those `reads` or `writes` name, and those annotated `Field` or `list[Field]`. `validate_params` gets them and raises on a bad combination (a mask of the wrong axis) before
  any data is read.
- **Implementations** do the work: `@implementation(step, name=..., accepts=..., produces=...)`, the step's parameters
  without their defaults. `accepts` and `produces` are required, per input and field or for the whole value (`{}` for
  anything), or a callable of the parameters; `produces` may also take the inputs' forms, so a selection says
  it holds its input read into memory. Implementations are named after the library they call (`scanpy`,
  `sklearn`, `numpy`, `anndata`); names are per step, and another package adds its own under its prefix
  (`rapids:gpu`). A plan names one with `impl:`, else the step's `default=` runs, so a package adding an
  implementation changes no existing plan; a plan written to YAML names every step's implementation and parameter.
- **The engine** gives each input holding only its declared reads (`select`: shared, not copied, read-only), and
  afterwards refuses undeclared writes, missing writes, removed or replaced fields, overwrites and forms other than
  declared; only then are the added fields put into the input.
- **Calling a step directly** on in-memory values works like scanpy (adds into the object), as a plan of that one step.
- **Names say what kind of step it is**: `add_*` only adds fields; plain verbs (`select`, `sort`, `concat`,
  `materialize`, `load`, `write`) make a new object or move data in or out.
- **Registration**: `@step("package:name", ...)` registers by a namespaced name; two packages registering one name is
  an error. Packages expose steps through the `annchain.steps` entry points, named like the step, so the command line
  and Nextflow find them by name. `annchain list` shows what is installed.
- **A step is not a Nextflow process**: steps run in memory inside a plan, and one plan is one process (§8).

### Masks

Masks are boolean fields, one parameter per axis: `mask_var` (a `var` field, as in `scanpy.pp.pca`) and `mask_obs` (an
`obs` field). Labels become a mask through one generic step:

```yaml
- step: anndata:add_mask
  inputs: {adata: adata}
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
- `add_zscore(use, out, mask_obs)`: scikit-learn's `StandardScaler`, fitted on `mask_obs`; `uns` holds mean and std.
- `add_whitening(use, out, method=zca|pca|cholesky, mask_obs, epsilon)`: `uns` holds method, mean, matrix, inverse.
- Applied to X they write a dense layer the size of X: fine for a few dozen markers; for scRNA apply them to a PCA.

## 5. AnnData steps

The `annchain-extra` package registers them:

  | step                                     | does                                                                                                                                                                                                                                                                                                       |
  | ---------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
  | `load`, `write`                          | §3                                                                                                                                                                                                                                                                                                         |
  | `add_split_labels`                       | train / val / test / all per row into an obs column; whole groups (`group_by`, explicit `test`/`val` lists or fractions), random rows without `group_by`; rows where the obs mask `shared` is true get `all`. Fractions draw from one base’s groups: for a split shared by several bases, name the groups. |
  | `add_mask`                               | a boolean obs or var field from a column and a list of values                                                                                                                                                                                                                                              |
  | `add_normalized`                         | total-count normalisation and optional log1p (`target_sum`, `log1p`)                                                                                                                                                                                                                                       |
  | `add_pca`, `add_zscore`, `add_whitening` | fitted on `mask_obs`, see §4                                                                                                                                                                                                                                                                               |
  | `add_materialized`                       | a lazy or backed field read into memory as a new field, for readers that need one                                                                                                                                                                                                                          |
  | `select`                                 | a new AnnData with the rows or columns a boolean `mask` or a `names` list picks; `names` also sets the order, so inputs selected with one list align; optional `rename` (applied after selecting; keys must be selected, new names unique)                                                                 |
  | `sort`                                   | a new AnnData ordered by obs (or var) columns, ties in input order                                                                                                                                                                                                                                         |
  | `concat`                                 | a new AnnData stacking a dict of AnnData along obs (`anndata.concat`), with a label column naming each row’s member                                                                                                                                                                                        |
  | `materialize`                            | the whole object in memory, lazy and backed fields read                                                                                                                                                                                                                                                    |

Which vars to select, in what order and under what names (common genes, renamed markers, orthologs, curated panels) is
the project’s choice, computed from var names in its own code and passed to `select`. There is no “common genes” step.

## 6. Plans, chains and the planner

A plan is data:

```yaml
inputs:
  cells: data/cells.zarr
steps:
  - {step: "anndata:load", inputs: {source: cells}, fields: [[obs, donor], [obs, condition], [layers, null]]}
  - {step: "anndata:add_mask", inputs: {adata: adata}, use: [obs, condition], values: [control], out: [obs, is_control]}
  - {step: "anndata:add_split_labels", inputs: {adata: adata}, group_by: [[obs, donor]], shared: [obs, is_control], out: [obs, split]}
  - {step: "anndata:add_mask", inputs: {adata: adata}, use: [obs, split], values: [train, all], out: [obs, is_fit]}
  - {step: "anndata:add_pca", inputs: {adata: adata}, use: [layers, null], mask_obs: [obs, is_fit], out: [obsm, pca], n_comps: 30}
  - {step: "anndata:write", inputs: {adata: adata}, target: prep/pca.zarr, fields: [[obs, split], [obsm, pca], [varm, pca], [uns, pca]]}
```

In YAML an input is a path or a list of paths, read by a load step as one `InputPaths`. In Python an input is a
value, and files are given explicitly as `InputPaths(...)`. Fields the plan adds that no write step takes are
**intermediates**: used in memory, never written (`[obs, is_fit]` above).

**The planner** checks a plan before anything runs, from metadata and declarations only (no data is read):

- every input exists, or an earlier plan of the chain writes it;
- every read is provided by a load or an earlier step, on the right input, and of a type the step takes;
- every handoff's forms agree: what a load or a step produces against what each reader's implementation accepts;
- no field is added twice or overwrites one that is there;
- unknown parameters and the step's own `validate_params` (a mask of the wrong axis);
- a step's new output takes a name no object has yet;
- targets: none exists, none is written twice.

It reports every problem at once and returns the bound steps. It does not execute, schedule, or choose steps or their
order. Not yet: declared shapes (`n_comps`, widths of `use` and `out`).

**Three ways to write a plan, all the same plan**: `chain.yml`; inline, `annchain chain --input cells=data/cells.zarr
then anndata:load source=cells ... then anndata:add_pca ...`; Python, `annchain.Plan(inputs={...},
steps=[annchain.PlanStep("anndata:add_pca", inputs={"adata": "adata"}, ...)])`.

**Ways to run it**: in memory, one process (`Plan.run`, `annchain chain`): each load reads only the fields it lists,
every step runs on the in-memory objects, only write steps go to disk. Plan by plan (a chain, below), each plan its own
process if wanted. Nextflow, §8.

### A name means one object

A step’s new output takes a name no object has yet (`outputs: {selected: shared_cells}` in a plan step renames it); it
cannot rebind an existing name.

### Chains of plans

```yaml
plans:
  prep:
    inputs: {cells: data/a.zarr}
    steps: [...]                      # load, split labels, mask, PCA, write out/prep.zarr
  graphs:
    inputs: {cells: [data/a.zarr, out/prep.zarr]}
    steps: [...]                      # load, neighbors, UMAP, write out/graphs.zarr
```

- **Plans link by paths**: a later plan's input is what an earlier plan's write step writes.
- **The whole chain is checked before any plan runs.** A path an earlier plan will write has the fields its write step
  takes (their forms are known once written), so a later plan reading a field the earlier one does not write fails the
  check. Under a prefix whose fields are known only once the earlier plan runs, a read is checked when it runs. `--plan NAME` checks and runs that plan alone; its inputs must exist.
- **Reruns are the workflow's.** annchain writes each target once and refuses a plan whose target exists; it does not
  decide whether a plan needs to run again. Run each plan as one workflow task (`annchain chain --plan`) and let the
  workflow skip unchanged tasks (Nextflow's `-resume` hashes a task's input files and script). Provenance is the
  workflow's too: annchain records nothing of its own in what it writes. Why:
  - deciding what to rerun is what a workflow manager is for; annchain's job is that one run is correct and leaves
    complete targets or none;
  - a skip can only be per plan, never per step: steps pass results in memory, so a skipped step would leave later
    steps without its output.
- A file with `inputs, steps` at the top is a chain of one plan, named `main`.
- `annchain chain -f chain.yml --plan graphs` runs one plan, e.g. as one workflow task; `--input NAME=PATH` and
  `--target OLD=NEW` replace that plan's inputs and target paths with the files a workflow engine staged.

## 7. Command line and Python

```text
annchain bind STEP [--impl NAME] --set KEY=VALUE ...   what a step reads and writes, as JSON
annchain check chain.yml                               the planner
annchain chain -f chain.yml [--plan NAME]              run a chain, plan by plan (or one plan); each plan in memory
annchain chain --input NAME=PATH then STEP ... then    an inline plan
annchain list                                          installed steps
```

`--set` values are YAML, so fields are lists and parameters keep their types. There is no discovery of stores from a
working directory: every file a plan reads is named in its inputs.

```python
import annchain
import annchain_extra

annchain_extra.add_pca(adata, use=["layers", None], out=["obsm", "pca"])  # in memory, checked
plan = annchain.Plan.load("chain.yml")
plan.check()
plan.run()
```

## 8. Nextflow

A project pipeline:

```text
CHECK     annchain check chain.yml              in the driver, before any task is submitted
PREP      annchain chain -f chain.yml --plan P  one task per plan (per dataset or prep variant)
FIT       <project train command> stores=...    one task per spec and seed
PREDICT / EVALUATE (annchain chains of project steps) / COLLECT / REPORT
```

- **One task per plan**: the data is read once and the plan's steps run in memory. Nextflow parallelises over
  datasets, prep variants and seeds; the cache covers the whole plan. Split a chain into more plans for different
  resources or environments, when a step is too expensive to rerun, or to free memory between parts.
- **Data passing**: an AnnData on disk is `(meta, base, [stores])`. Tasks stage the base and stores as symlinks; only
  small stores are written. Bases are never copied. Needs a filesystem every task sees, such as a cluster's shared
  filesystem.
- **Checks**: whole-chain in the driver (needs the chain as data); each task re-checks its plan on the staged files
  before running it.
- **Caching**: bases and stores are written once and never modified, so Nextflow's default cache keys are safe; no content hashing of
  large zarr files.
- **Environments**: the core depends only on fast-array-utils, numpy, pyyaml and session-info2, so it installs in every
  model's environment. AnnData support (its type, load and write, and the analysis steps) is the `annchain-extra`
  package, which adds anndata, pandas, dask, zarr and h5py, and with its `scanpy` extra scanpy and scikit-learn. A plan
  whose steps need another environment (e.g. one using scConcept, a single-cell foundation model that pins its own
  torch) runs there.
- Generating the Nextflow workflow from `chain.yml` (as Viash generates modules from a config) is worth it only once
  chains have many plans; until then one generic `ANNCHAIN_CHAIN` process, given `--plan` (and `--input` / `--target` for staged files), covers prep. One plan is
  one process; the steps inside it never are.

## 9. Projects

- **Project steps** are ordinary `@step` contracts with their implementations, in the project's package, exposed through `annchain.steps` entry
  points and used in chains by name. They are checked like built-ins.
- **`preprocess.py` generates the chain**: it computes the project's choices from metadata (var names to select and
  rename, condition vocabularies, groups to hold out) and writes `chain.yml` with every value resolved. It takes the input
  paths and the output path from the user; running is always annchain's job. The written chain records exactly how the
  data was prepared and reruns without the project's code.
- **Training commands** read a base and its stores with `annchain_extra.load(InputPaths([base, *stores]),
  fields=[...], backed=[...])`, arrays left on disk for streaming.
- **Notebook steps**: `@step` and `@implementation` in a notebook work for in-memory and Python runs. A name is
  registered once per process, so running a cell that declares a step again raises: restart the kernel. Exporting a
  chain that uses a step defined in `__main__` is flagged: it cannot rerun outside that session.
- **Tutorial shape**: `python -m <project>.preprocess ... -o chains/prep.yml` → `annchain chain -f chains/prep.yml` →
  `<project>-train ...` → `annchain chain -f chains/eval.yml` → `python -m <project>.report`.

### Imputing flow-cytometry panels

CITESeq-Imputation predicts a new flow-cytometry marker panel from an old one. Covered by the AnnData steps: `select`
with the project’s marker list and renames (`CD41a → CD41`, `EPCR → CD201`), `add_split_labels`, `add_mask`, `add_pca` /
`add_zscore` / `add_whitening`. No project steps are needed for prep.

### Perturbation models

cf-train trains models of how cells respond to perturbations (drug9 is one of its datasets) and finetunes them.
Project steps, replacing scripts that write into data files or produce `.npz` files (a dataframe result is an opaque
value, written by a project write step):

- `add_condition_codes(adata; line, pert, is_control, lines, perts, out)`: `[obsm, out]` = `[line code, pert code,
  is_control]` per cell, `[uns, out]` = the vocabularies. Replaces `write_pbcond.py` and `[obsm, _pbcond]`. The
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
  obsm key written into the data file and `_check_targets`.

Finetuning (the `X_state` head, scConcept) and decoder training stay training commands that write model folders.
Embedding cells with a trained encoder returns to annchain as `add_embedding` (§10).

## 10. Open

- **Separator** for inline chains: `then` is used; `!` (the gst-launch / GDAL precedent) needs quoting in shells.
- **Inverse transforms**: an `inverse=` function per fitted step, or `annchain.invert(chain, field)`, to map predictions
  back through whitening, z-score and PCA.
- **File-valued parameters** (a model folder, a gene-mapping table): declared so the planner checks they exist and
  Nextflow stages and caches them. Needed for `add_embedding`.
- **`add_embedding`**: apply a model folder (found by its `config.json` type through modelbinder, a library that saves
  and loads model folders) to write `[obsm, out]`.
- **Resource and environment labels** per plan (`gpu`, `env=concept`) for Nextflow.
- **Value checks before running**: e.g. `add_mask` values among a column's categories; needs the categories, read
  from the file.
- **Writers for opaque values** (a DataFrame, a model): undecided; today a project writes one with its own write step.
- **Loading a collection** from several stores in one step: collections come from Python or from steps today.
- **Column-level reads** (`["layers", null, null, "CD3"]`): nothing uses them yet.
- **Virtual composition** (a base plus stores as one kerchunk reference, from anndata-virtual-steps, an earlier
  prototype of this engine) is an optional reader on top of this engine, not part of it.

## 11. What it replaces

- `clibinder-split`, a tool that wrote train/val/test split files: `add_split_labels` writes the labels; there is no
  separate split format.
- anndata-virtual-steps' `anndata-fields`: this is its engine, with declarations moved from Nextflow `meta.yml` onto the
  Python function.
- In-place writes into data files (the `write_obs_column` / `write_preprocessing` of flowrun, a Nextflow pipeline,
  cf-train's `write_pbcond.py` and PCA written into the data file): stores written next to the base instead.
- A generic `fit()` inside model libraries: libraries keep building blocks (the trainer helpers of sckitflow, a
  flow-matching toolbox for single-cell data); each project's training command composes them and loads what it needs.
