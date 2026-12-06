# annchain specification

Version 0.3, draft, December 2026.

This document states what annchain guarantees and what it requires of the steps it runs: where data passes as files
and where in memory, in which form a step receives it, who converts it, and what an implementation of a step must
satisfy. The design document explains why; this one says what must hold. Where they disagree, this one wins.

annchain reuses the scverse stack rather than defining its own: elements are what anndata reads and writes, data on
disk reaches streaming steps as dask arrays from anndata’s lazy reader, and steps compute with scanpy,
fast-array-utils and dask. Where this document leaves something to those libraries, it behaves as they do.

## 1. Conventions

The key words MUST, MUST NOT, SHOULD, SHOULD NOT and MAY are to be read as in RFC 2119. Section 9.2 is not normative.
Appendix A lists where the current implementation does not conform; Appendix B lists the choices this draft makes.

## 2. Terms

- **Object**: a value known in a plan by a name.
- **Kind**: how the engine addresses an object. `anndata` and `dataframe` objects are addressed by field; a `typed`
  object (a step declares it with `typed()`) only as a whole. There are no others.
- **Field**: an address in an object. For AnnData, a list `[slot, key]`: `slot` one of `obs`, `var`, `obsm`, `varm`,
  `obsp`, `varp`, `layers`, `uns`; `key` a non-empty string, or `null` with `layers` only, meaning X. This is
  `anndata.acc`'s notation, extended with `uns`. For a DataFrame, a column: `["delta"]`.
- **Element**: the value at a field. An **array element** is the element at X, a layer, or an `obsm`, `varm`, `obsp`
  or `varp` key whose value is an array (numpy, scipy sparse, dask). Every other element (`obs` and `var` columns,
  `uns` entries, DataFrames under `obsm`/`varm`, DataFrame columns) is a **metadata element**.
- **Base**: a store that holds a whole object: an input given to a chain, or a new object a plan wrote. **Output
  store**: a store holding the obs and var names and only the fields one step or plan added to one AnnData. **View**:
  a base and its output stores, read as one AnnData.
- **Declaration**: a step's inputs (name, kind, fields read), its outputs (fields
  written to inputs; new objects and their fields) and its parameters with their defaults. A parameter is
  **field-valued** when the declaration names it among the fields read or written; its value is a field. A
  **whole-object read** is an input declared to read every field (`reads="*"`).
- **Implementation**: a named function with the step's signature, and the forms it accepts and produces per field
  (and per typed port). A step is a name, a declaration and its implementations: the decorated function is the
  `reference`, others are registered by name (§9.1).
- **Plan**: inputs, steps and write targets, run in one process. **Chain**: named plans, a later one reading what an
  earlier one wrote. **Target**: a path, with the fields written there, or without fields (§8.3). **Intermediate**: a
  field a plan adds to an input AnnData that no target takes, or a new object no target takes.
- **Engine**: the code that runs steps: a plan run, a single-step run (`annchain run`), a direct call. **Planner**: the
  code that checks a plan or chain before anything runs.
- **Form**: a registered type ID naming one representation of a value, with a predicate that recognizes it from
  metadata alone, and optionally an opener (path to value) and a writer (value to path). Built-in forms are listed in
  §6.3; packages register their own with namespaced IDs.

## 3. Fields and elements

- In chain files and on the command line (both YAML) and in stored attrs, a field MUST be a list. In Python an
  `anndata.acc` reference MAY be given instead; a reference into part of an element (`A.obsm["pca"][:, 0]`) means the
  whole element. A dotted string (`"obsm.pca"`) MUST be refused.
- A mask is an `obs` or `var` field of numpy dtype `bool`. The implementation taking it MUST refuse anything else,
  pandas' nullable `boolean` included (annchain's `mask` helper does). The planner does not check it.
- A new DataFrame's columns are declared from the parameters, so they cannot depend on the data: a result with one
  column per gene or per group is an AnnData. A DataFrame's index and column names MUST be unique strings, and its
  index name MUST NOT be a column name (anndata's dataframe encoding has no other).
- Element types are not restricted beyond this section; a step that accepts fewer (only dense, only floating point)
  says so in its documentation and raises on the others.

## 4. Storage

- Stores are zarr v3, written by anndata with the zarrs codec pipeline and sharding. A `.h5ad` file MAY be a base
  given to a chain; the engine reads each of its elements a step needs into memory, never lazily.

- A base given to a chain MUST NOT be written to. Every store a plan or step writes is written once and never
  changed.

- Every store annchain writes MUST carry, in its root group attrs under the key `annchain`:
  - an output store: `{"fields": [...], "base": H, "step": S}`;
  - a new object, AnnData or DataFrame: `{"step": S}`.

  `H`, the **base hash**, is the first 16 lowercase hex digits of the SHA-256 of the UTF-8 bytes of: the obs names
  joined by `\0`, then `\1`, then the var names joined by `\0`, then `\1`. `S` is what wrote the store: a single
  step's resolved declaration (name, parameters, reads, writes) with `"read"`, the fingerprints of the stores it
  read, or `{"plan": P, "read": R}` for a plan (§8.4), or
  `null` when that cannot be recorded (§8.4).

- An output store MUST only be combined with a base whose hash equals its `base`. A view MUST refuse two of its stores
  holding the same field.

- A store MUST be written under a temporary name in the same directory and renamed to its path once complete, attrs
  included. A path therefore holds either nothing or a complete store.

## 5. Steps

### 5.1 Calling convention

An implementation is called as `fn(**inputs, **params)`: one keyword argument per declared input (the function’s
parameters before `*`), then the parameters (keyword-only).

- An AnnData input is an AnnData holding the input's obs and var names and exactly its declared reads. The
  implementation adds each declared write by assigning into it: `adata.obsm["pca"] = ...`, `adata.obs["split"] =
  ...`, `adata.uns["pca"] = ...`, `adata.X = ...`.
- A DataFrame input is a DataFrame with its declared columns. DataFrame inputs are only read; a step makes new
  DataFrames as new outputs.
- New outputs are returned: nothing (`None`) when there are none, the object when there is one, a dict from output
  name to object when there are several.

### 5.2 What the engine guarantees

Before the call, the engine MUST ensure that every declared read exists, each array element is in a form the
implementation accepts (§6.3), and parameters have their defaults filled in, unknown names refused and field-valued
ones converted to fields.

What a step is given is shared where that is safe and copied where it is not:

- A numpy array, and the data, indices and indptr arrays of an in-memory sparse matrix, MUST be given as read-only
  views of the plan's arrays, with their index dtypes as stored. Writing into them raises. A dask array is given as
  it is (dask arrays are not changed in place).
- Every other element MUST be given as a copy (pandas' copy-on-write counts).
- A whole-object read is the exception: the step gets a copy of the whole object, arrays included and writable, which
  doubles its memory.

### 5.3 What an implementation guarantees

An implementation:

1. MUST add exactly its declared writes and nothing else, to the inputs they belong to, and return exactly its
   declared new outputs, each of the declared kind with exactly the declared fields;
2. MUST NOT change an input's obs or var names, or replace or remove an element it was given;
3. MUST NOT change an element it was given in place, including structural changes to a sparse matrix (an assignment
   at a structural zero, sorting its indices); one that needs another layout copies first;
4. MUST give written elements in a form its implementation declares for them, or in memory where it declares none;
5. MUST NOT read anything but its inputs and parameters (no paths, no environment), and MUST NOT keep references to
   them after returning. A written element or new output MAY share memory with what the step was given (an AnnData
   view of an input, an input array as a new layer): it is read-only, and anndata copies it where a later change
   needs to.

scanpy functions called on the AnnData a step was given can break 1–4 (they add `varm` and `uns` keys of their own,
turn string columns categorical in place, return dask arrays for dask input). An implementation SHOULD call them on
arrays or on a scratch AnnData, compute dask results, and assign only its declared writes.

After each call the engine MUST check 1, 2 and 4 on every input and output and refuse a violation with an error
naming the step. 3 is refused where it would write into a read-only array or change an `obs` or `var` column, and
otherwise has no effect (§5.2). 5 cannot be checked.

## 6. Data passing

### 6.1 Files and memory

  | between                            | data passes                                                  | decided by                   |
  | ---------------------------------- | ------------------------------------------------------------ | ---------------------------- |
  | two plans                          | as files: the earlier plan’s targets, read by the later plan | the chain, by its plans      |
  | two steps of one plan              | in memory: the plan’s objects, given to each step as in §5.2 | the engine                   |
  | the engine and a step              | in memory, or in a form the implementation accepts (§6.3)    | the declaration and the plan |
  | a single-step run (`annchain run`) | files in, files out                                          | the workflow calling it      |

- A plan MUST write no store but its targets (under their temporary names, §4), and those only after its last step
  has succeeded. It MUST NOT write a value and read it back.
- Intermediates MUST NOT be written.
- A later plan MUST read an earlier plan's results only through the earlier plan's targets.
- Where data passes as a file is therefore decided by where the chain's plans begin and end; a step cannot change it.
- A field passed across a plan boundary comes back as anndata's reader returns it, which may differ in type from what
  was written (a `csr_array` is read back as a `csr_matrix`; §6.5 for strings).

### 6.2 Loading

When a plan starts, for each input on disk the engine MUST choose one load per field from the stored encoding and the
forms every reader of that field accepts (every field, for a whole-object read), except fields made by earlier steps of
the plan: the lazy form when one reader accepts it and every other accepts it or its eager block form; else the eager
form when every reader takes it; else, for field reads, the backed form when every reader accepts it; else the plan is
refused before anything runs. Metadata elements are always loaded. A field MUST be loaded into
memory at most once per plan; a lazy element MAY be read from disk more than once by the step that holds it.

In-memory objects (given to a plan, or to a direct call) are used as given: their lazy elements are loaded for a step
that does not accept their form and passed as they are (any chunking) to one that does; the fields a plan or call
adds are added into them, intermediates included. If a plan fails part-way, the fields its earlier steps added stay
in those objects, so a rerun needs fresh ones. A single-step run loads the reads the step does not take lazily.

### 6.3 Forms

  | group  | built-in forms (`annchain.types`)                                                                                                                                                                                                               |
  | ------ | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
  | eager  | `NUMPY`, `SCIPY_CSR`, `SCIPY_CSC` (matrix or array), as anndata reads them                                                                                                                                                                      |
  | lazy   | `DASK_NUMPY`, `DASK_CSR`, `DASK_CSC`: a `dask.array.Array` from `anndata.experimental.read_elem_lazy`, dense in the stored chunks, CSR in blocks of 1,000 rows, CSC in blocks of 1,000 columns; sparse chunks have int32 indices where they fit |
  | backed | `ZARR_ARRAY`, `CSR_DATASET`, `CSC_DATASET` (field reads from zarr only), and `ZARR_GROUP` for typed ports                                                                                                                                       |

- A field an implementation declares no forms for accepts any value except a lazy or backed one, which is computed
  first (§7). One with declared forms receives only those, except that a lazy element whose blocks have a declared
  eager form is computed to it once.
- An implementation that declares several forms for a field MUST handle each, and give the same result for each,
  within the tolerance it documents (for example by using the same solver: scanpy's PCA picks another default solver
  for dask input than for numpy).
- A step SHOULD compute a lazy element with tools that take dask arrays (scanpy, fast-array-utils, dask) rather than
  loops of its own. Rechunking (to row blocks, say) is the step's own conversion (§7).
- Memory is then about one chunk per worker of the configured dask scheduler, plus what the step keeps. How large a
  chunk is follows from how the store was written; a store written whole by anndata's defaults has 2-D tiles, not
  row blocks.

### 6.4 Lifetime and memory

- An element loaded or made in a plan stays in memory until the plan ends; the engine MAY free an intermediate after
  its last reader. The engine MUST NOT keep a plan's objects after it ends (a chain run does not collect them), so
  each plan boundary frees what nothing else holds.
- A plan's peak memory is about what it loads, plus what its steps add, plus copies for whole-object reads (§5.2),
  plus the largest step's working memory. The engine does not bound it; the chain's author bounds it by placing plan
  boundaries and by using implementations that accept lazy forms.

### 6.5 Writing

When a plan’s last step has succeeded, the engine MUST write each target (§8.3):

- for an input AnnData on disk, the fields the target takes, as an output store (a scratch AnnData holding the names
  and those fields, written with anndata's `write_zarr`);
- for a new object, the whole object as a new base, with every field it holds when the plan ends (`write_zarr` for an
  AnnData, `write_elem` for a DataFrame);
- for an in-memory input AnnData: with one target without fields, the whole object as a new base (`write_zarr`); with
  named targets, output stores, as for an input on disk.

Elements are written as those anndata functions write them, with their defaults; the engine itself MUST NOT convert
them. AnnData resolves field writers when it writes the target. An unsupported field fails the write and triggers
rollback (§8.5). AnnData writes a list as one array and may convert an item it could not write on its own (a Zarr
group becomes its keys); an implementation does not write such an item (§5.3, rule 4). `write_zarr` turns string `obs` and `var` columns with repeated values into categoricals, and does so in the
object it writes: a new object or an in-memory input written whole changes in memory too; an output store’s scratch
AnnData does not touch the plan’s objects.

## 7. Conversions

The engine converts between forms; a step converts within one. Precisely:

  | conversion                                                         | done by                                                |
  | ------------------------------------------------------------------ | ------------------------------------------------------ |
  | disk to memory (loading)                                           | the engine, with anndata’s reader                      |
  | disk to lazy                                                       | the engine, with `anndata.experimental.read_elem_lazy` |
  | memory to disk (writing targets)                                   | the engine, with anndata’s writers                     |
  | lazy to memory, for a step that takes only the in-memory form      | the engine (`compute`)                                 |
  | dtype, dense to sparse or back, CSR to CSC, contiguity, rechunking | the step, on its own copy                              |
  | rows or columns: subsetting, reordering, renaming                  | steps (`select`, `sort`), never the engine             |

- The engine MUST NOT perform any conversion not in this table.
- A step that converts SHOULD document the cost (for example: "densifies X").

## 8. Plans and chains

### 8.1 Checking

- A plan MUST be checked in full before any of its steps runs, and a chain before any of its plans runs, from
  declarations, store metadata and the obs and var names of the inputs (for the base hash); no element is read.
- The planner MUST refuse a plan in which a step reads a field neither its input nor an earlier step provides, writes
  a field that exists, binds one object to two of its inputs, or gives a new output a name in use.
- The planner MUST refuse a plan no load satisfies (§6.2), a produced form no later reader accepts, and a typed
  target whose form has no writer (§9.1).
- The planner SHOULD report every problem at once; it MAY stop at the first problem within one step's parameters.

### 8.2 Names

- A name means one object in a chain; it MUST NOT be rebound, and a later plan MUST NOT make an object under a name an
  earlier plan uses.
- A later plan refers to an earlier plan's object by `{plan: <name>}` under the same object name. It sees, for an
  AnnData input on disk, the fields the input had plus those the earlier plan's targets hold; for a new object, all
  of its fields. A read of anything else MUST be refused.

### 8.3 Targets

- A target MUST name only fields the plan adds to that object. No field MAY go to two targets; no path MAY appear
  twice (paths are compared resolved). For an input on disk, at most one target MAY be without fields; it takes every
  added field the others do not name, as an output store.
- A new object has at most one target, without fields; one without a target is an intermediate.

### 8.4 Resume

- A plan records, with each target, `{"plan": P, "read": R}`: `P` the plan as data, `R` for each input the
  fingerprints of the stores it read. A store's fingerprint is what annchain recorded wrote it, if anything;
  otherwise its base hash for an AnnData, or for a DataFrame `{"index": <the base hash of its index with no var
  names>, "columns": <its sorted column names>}`.
- A plan is **done** when all its targets exist and each records this `P` and `R`. A done plan MUST be skipped.
- Targets from anything else, from this plan on other inputs, or only some of the plan's targets, MUST be refused:
  outputs are written once and removed by hand.
- A plan with no targets is never done. A plan that cannot be recorded (in-memory inputs, a step defined in
  `__main__`, a parameter YAML cannot hold) records `null`, is never done, and a rerun MUST be refused while its
  targets exist.
- Resume never recomputes a done plan, so it does not require steps to be deterministic. Settings that do not change
  results (chunk sizes, thread counts) belong in dask's or anndata's configuration, not in step parameters, where
  they would make a different plan.

### 8.5 Failure

- A plan whose step fails writes nothing (§6.1).
- A plan whose write fails MUST remove every target of that plan already written, and any temporary store, before
  raising. Earlier plans of the chain keep their targets.

## 9. Implementations and backends

### 9.1 Rules for several implementations of one step

- Every implementation of a step MUST share its logical declaration (inputs, reads, writes,
  new outputs, parameters and defaults). Implementations declare their accepted and produced
  representation forms separately.
- A plan step with alternatives MUST name an implementation with `impl:`. A step with only
  its reference implementation MAY omit it. Standalone store execution uses `--impl` under the
  same rule. A direct Python call to the decorated function uses the reference.
- The planner MUST reject a missing required choice or an unknown implementation, check compatible
  forms where they are known from declarations, and decide loading (§6.2) using the selected
  implementation. The engine MUST validate the observed forms at handoff. The explicit choice is
  part of the plan record (§8.4). [Typed implementations](typed_implementations.md) describes how this version
  declares and checks forms, and its limits.
- Given the same inputs in the same form, an implementation MUST return, for every array element it writes, the
  reference's element type (dense or sparse, its format) and dtype, and values within a tolerance the step documents
  per field (for PCA: each component equal up to sign, within a stated rtol and atol). A step with several
  implementations MUST have a test that runs every installed one on the same inputs and checks this.

### 9.2 Expected fit of what is not designed (not normative)

- **GPU**: a device form (cupy arrays, or dask arrays of cupy chunks, as rapids-singlecell uses them), moved there
  once by the engine with rapids-singlecell's or cupy's conversion and kept there for later device steps. This needs
  the type rule of §9.1 relaxed to "the reference's type, on the device", and a decision on what "installed" means (a
  GPU present, not only cupy importable). Read-only cannot be enforced on device.
- **Compiled code in the same process** (Rust through PyO3 and rust-numpy, C++): the Python function is the
  implementation and receives the forms of §6.3; borrowing arrays read-only and releasing the GIL is its business.
- **A separate program** would implement a single-step run, reading a view and writing stores as in §4. Its protocol
  (arguments, parameters, exit status) is not specified, and it could only read data on disk, so within a chain it
  would be a plan of its own.

## Appendix A. Where the current implementation does not conform

- §9.1: compatibility checks for runtime-dependent forms can be completed only at execution.

## Appendix B. Choices this draft makes

Each could reasonably go the other way.

- The lazy forms are dask, from anndata's lazy reader; it is what scanpy and dask take, so steps reuse them instead of
  streaming by hand. Backed forms (zarr arrays, anndata's backed sparse datasets) are for implementations that stream
  by hand, as training loaders (annbatch) do, and for `annchain.open_view`.
- `.h5ad` bases are read into memory, though anndata's lazy reader could read them lazily.
- The engine never changes dtype, sparse layout or chunking (§7), and writes with anndata's defaults (§6.5).
- An implementation receives only the forms it declares (§6.3); the planner refuses a plan no load satisfies rather
  than converting between lazy and backed forms.
- The implementation is chosen per step in the plan, not by what is installed (§9.1), so a chain gives the same result
  on every machine.
- A step can return a declared Dask field. AnnData computes the graph as it writes the target (§6.5), after all steps
  succeed, reading the plan's inputs again: they MUST NOT change until the plan has written its targets.
