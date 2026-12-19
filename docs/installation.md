# Installation

annchain needs Python {{ requires_python }}.
We recommend [uv][], which installs Python for you and keeps each project’s dependencies in their own virtual environment.

## PyPI

Install [annchain](https://github.com/theislab/annchain) from [PyPI][]. It registers the AnnData type and its load,
write and analysis steps, and installs the engine, `annchain-core`, with it. `annchain-core` alone has no type and no
steps.

:::::{tab-set}
::::{tab-item} uv
:sync: uv

```bash
uv add "annchain[scanpy]"
```
::::

::::{tab-item} Pip
:sync: pip

```bash
pip install "annchain[scanpy]"
```
::::
:::::

[pypi]: https://pypi.org/project/annchain

## Development version

Install both from GitHub in one command, so annchain does not take annchain-core from PyPI:

:::::{tab-set}
::::{tab-item} uv
:sync: uv

```bash
uv add git+https://github.com/theislab/annchain-core.git "annchain[scanpy] @ git+https://github.com/theislab/annchain.git"
```
::::

::::{tab-item} Pip
:sync: pip

```bash
pip install git+https://github.com/theislab/annchain-core.git "annchain[scanpy] @ git+https://github.com/theislab/annchain.git"
```
::::
:::::

The `scanpy` extra adds scanpy, which the `scanpy:` steps (`scanpy:add_normalize_total`, `scanpy:add_log1p`,
`scanpy:add_highly_variable_genes`, `scanpy:add_pca`) need; loading, writing, reshaping and labels work without it. With `annchain-core` alone there
is no AnnData type and no steps: `annchain list` prints nothing.

## Zarr writes

[annchain](https://github.com/theislab/annchain)’s `anndata:write` writes Zarr v3, and AnnData chooses
chunks and shards for eligible arrays, sparse matrix components included. Its `anndata:load` and `anndata:write` read
and write with the [zarrs](https://github.com/zarrs/zarrs-python) codec pipeline.

To work on annchain itself, see {doc}`contributing`.

[uv]: https://docs.astral.sh/uv/
