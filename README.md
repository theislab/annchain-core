# annchain

[![Tests][badge-tests]][tests]
[![Documentation][badge-docs]][documentation]

[badge-tests]: https://img.shields.io/github/actions/workflow/status/theislab/annchain/test.yaml?branch=main
[badge-docs]: https://app.readthedocs.org/projects/annchain/badge/

Chained steps on AnnData that declare the fields they read and write, and write only those.

- A step gets only the fields it declares and may add only the fields it declares; it never writes into its input.
  On disk, what it adds goes to a small *output store* next to the untouched data.
- Fields are `anndata.acc` JSON lists everywhere: `["obsm", "pca"]`, `["layers", null]` for X.
- A chain is checked as a whole before anything runs: every read provided, nothing overwritten, no unknown
  parameter.
- The same step runs in Python (in memory, like scanpy), from the `annchain` command, or as a workflow task.

```bash
annchain chain --input hid=data/hid.zarr --write hid=prep.zarr \
  then annchain:add_split_labels adata=hid group_by='[drug]' out='[obs, split]' \
  then annchain:add_mask adata=hid use='[obs, split]' values='[train]' out='[obs, is_fit]' \
  then scanpy:add_pca adata=hid use='[layers, null]' mask_obs='[obs, is_fit]' out='[obsm, pca]'
```

See the [quickstart][] and the [design][].

## Getting started

Please refer to the [documentation][],
in particular, the [API documentation][].

## Installation

<!-- TODO  - replace dev version with PyPI version once released -->
Add `git+https://github.com/theislab/annchain.git` to your dependencies.
The scanpy-like steps (`scanpy:add_pca` and others) are the `annchain-scanpy` plugin:
`annchain-scanpy @ git+https://github.com/theislab/annchain.git#subdirectory=plugins/annchain-scanpy`.

For more details, see the [installation][] section in the docs.

## Release notes

See the [changelog][].

## Contact

For questions and help requests, you can reach out in the [scverse discourse][].
If you found a bug, please use the [issue tracker][].

## Citation

> t.b.a

[quickstart]: https://github.com/theislab/annchain/blob/main/docs/quickstart.md
[design]: https://github.com/theislab/annchain/blob/main/docs/design.md
[scverse discourse]: https://discourse.scverse.org/
[issue tracker]: https://github.com/theislab/annchain/issues
[tests]: https://github.com/theislab/annchain/actions/workflows/test.yaml
[documentation]: https://annchain.readthedocs.io
[installation]: https://annchain.readthedocs.io/page/installation.html
[changelog]: https://annchain.readthedocs.io/page/changelog.html
[api documentation]: https://annchain.readthedocs.io/page/api.html
