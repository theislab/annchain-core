# annchain-core

⚠️Warning: no stable api yet. Design is under process.

[![Tests][badge-tests]][tests]
[![Documentation][badge-docs]][documentation]

[badge-tests]: https://img.shields.io/github/actions/workflow/status/theislab/annchain-core/test.yaml?branch=main
[badge-docs]: https://app.readthedocs.org/projects/annchain/badge/

Chained steps that declare the fields they read and write, checked as a whole before anything runs.

- A step is a function that declares its data inputs and their types, the fields it reads and adds, and its new
  outputs. A step that needs, say, an array in memory checks it at the start of its body.
- A step borrows the fields it reads and returns its declared writes. The engine adds them to the plan’s objects.
- Data enters a **plan**, a list of steps over named objects, through a load step and leaves through a write step. The
  paths write steps write to, the **targets**, are written once, unless marked `overwrite`.
- A plan, or a **chain** of plans linked by paths, is checked as a whole before anything runs: every read provided
  by an input or an earlier step, nothing overwritten, and no unknown or invalid parameter.
- Run steps in a plan. In Python, `Plan.run()` leaves supplied objects unchanged and returns a dict of the results
  named by `returns`, or `{}` if none were requested.

Types and steps are registered by plugins: [annchain][], the package most people install, makes AnnData a type whose fields are named by JSON lists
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

The `annchain` command comes with [annchain][]; this engine has no command of its own. See the [quickstart][] and
the [specification][].

## Getting started

Please refer to the [documentation][],
in particular, the [API documentation][].

## Installation

```bash
pip install "annchain[scanpy]"
```

installs this engine, `annchain-core`, with AnnData support: its type, load and write, and steps such as
`anndata:add_pca`. `pip install annchain-core` installs the engine alone, imported as `annchain_core`;
`import annchain` gives the AnnData steps and re-exports the engine.

For more details, see the [installation][] section in the docs.

## Release notes

See the [changelog][].

## Contact

For questions and help requests, you can reach out in the [scverse discourse][].
If you found a bug, please use the [issue tracker][].

## Citation

> t.b.a

[annchain]: https://github.com/theislab/annchain
[quickstart]: https://github.com/theislab/annchain-core/blob/main/docs/quickstart.md
[specification]: https://github.com/theislab/annchain-core/blob/main/docs/spec.md
[scverse discourse]: https://discourse.scverse.org/
[issue tracker]: https://github.com/theislab/annchain-core/issues
[tests]: https://github.com/theislab/annchain-core/actions/workflows/test.yaml
[documentation]: https://annchain.readthedocs.io
[installation]: https://annchain.readthedocs.io/page/installation.html
[changelog]: https://annchain.readthedocs.io/page/changelog.html
[api documentation]: https://annchain.readthedocs.io/page/api.html
