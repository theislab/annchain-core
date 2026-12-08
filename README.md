# annchain

⚠️Warning: no stable api yet. Design is under process.

[![Tests][badge-tests]][tests]
[![Documentation][badge-docs]][documentation]

[badge-tests]: https://img.shields.io/github/actions/workflow/status/theislab/annchain/test.yaml?branch=main
[badge-docs]: https://app.readthedocs.org/projects/annchain/badge/

Chained steps that declare the fields they read and write, checked as a whole before anything runs.

- A step is a contract: its data inputs and their types, the fields it reads and adds, its new outputs. Its code is
  one or more named implementations, each declaring the **forms** it takes and makes. A form is how a field is held:
  a SciPy CSR matrix in memory, a dask array, an array left on disk.
- A step gets only the fields it reads, its arrays read-only, and may add only the fields it declares.
- Data enters a **plan**, a list of steps over named objects, through a load step and leaves through a write step. The
  paths write steps write to, the **targets**, are published together once every step has run, and never overwritten.
- A plan, or a **chain** of plans linked by paths, is checked as a whole before anything runs: every read provided,
  every **handoff** (a field one step makes and a later step reads) in a form the reader takes, nothing overwritten, no
  unknown parameter.
- The same step runs in Python (in memory, like scanpy), from the `annchain` command, or as a workflow task.

Types and steps are registered by plugins: `annchain-extra` makes AnnData a type whose fields are named by JSON lists
(`[obsm, pca]`, `[layers, null]` for X), with its load, write, select, sort, concat and analysis steps. `anndata:load`
reads a **base**, any AnnData file, together with the **stores** `anndata:write` wrote for it. `anndata:write` writes a
new store: every field of its input, or only those its `fields` lists.

```bash
annchain chain --input cells=data/cells.zarr \
  then anndata:load source=cells fields='[[obs, drug], [var, shared], [layers, null]]' \
  then anndata:add_split_labels adata=adata group_by='[[obs, drug]]' out='[obs, split]' \
  then anndata:add_mask adata=adata use='[obs, split]' values='[train]' out='[obs, is_fit]' \
  then anndata:add_pca adata=adata use='[layers, null]' mask_obs='[obs, is_fit]' out='[obsm, pca]' \
  then anndata:write adata=adata target=pca.zarr fields='[[obs, split], [obsm, pca], [varm, pca], [uns, pca]]'
```

See the [quickstart][] and the [specification][].

## Getting started

Please refer to the [documentation][],
in particular, the [API documentation][].

## Installation

<!-- TODO  - replace dev version with PyPI version once released -->
Add `git+https://github.com/theislab/annchain.git` to your dependencies. AnnData support (its type, load and write, and
steps such as `anndata:add_pca`) is the `annchain-extra` package: add `annchain-extra[scanpy] @
git+https://github.com/theislab/annchain-extra.git` too, in the same command, so that it does not take the older
`annchain` release from PyPI.

For more details, see the [installation][] section in the docs.

## Release notes

See the [changelog][].

## Contact

For questions and help requests, you can reach out in the [scverse discourse][].
If you found a bug, please use the [issue tracker][].

## Citation

> t.b.a

[quickstart]: https://github.com/theislab/annchain/blob/main/docs/quickstart.md
[specification]: https://github.com/theislab/annchain/blob/main/docs/spec.md
[scverse discourse]: https://discourse.scverse.org/
[issue tracker]: https://github.com/theislab/annchain/issues
[tests]: https://github.com/theislab/annchain/actions/workflows/test.yaml
[documentation]: https://annchain.readthedocs.io
[installation]: https://annchain.readthedocs.io/page/installation.html
[changelog]: https://annchain.readthedocs.io/page/changelog.html
[api documentation]: https://annchain.readthedocs.io/page/api.html
