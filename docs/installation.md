# Installation

annchain needs Python {{ requires_python }}.
We recommend [uv][], which installs Python for you and keeps each project’s dependencies in their own virtual environment.

<!--
## PyPI

Install the latest release from [PyPI][]:

:::::{tab-set}
::::{tab-item} uv
:sync: uv

```bash
uv add annchain
```

::::

::::{tab-item} Pip
:sync: pip

```bash
pip install annchain
```

::::
:::::

[pypi]: https://pypi.org/project/annchain
-->

## Development version

Install the latest development version from GitHub:

:::::{tab-set}
::::{tab-item} uv
:sync: uv

```bash
uv add git+https://github.com/theislab/annchain.git
```
::::

::::{tab-item} Pip
:sync: pip

```bash
pip install git+https://github.com/theislab/annchain.git
```
::::
:::::

## Zarr writes

`anndata:write` writes Zarr v3, and AnnData chooses chunks and shards for eligible arrays, sparse matrix components
included. [annchain-extra](https://github.com/theislab/annchain-extra) adds `zarrs` implementations of `anndata:load`
and `anndata:write`, which read and write with the [zarrs](https://github.com/zarrs/zarrs-python) codec pipeline; a
plan then names one with `impl:`.

To work on annchain itself, see {doc}`contributing`.

[uv]: https://docs.astral.sh/uv/
