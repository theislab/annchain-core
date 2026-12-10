# Installation

annchain needs Python {{ requires_python }}.
We recommend [uv][], which installs Python for you and keeps each project’s dependencies in their own virtual environment.

## PyPI

Install annchain and, for AnnData, its [annchain-anndata](https://github.com/theislab/annchain-anndata) plugin from
[PyPI][]. The plugin registers the AnnData type and its load, write and analysis steps, and installs annchain with it.

:::::{tab-set}
::::{tab-item} uv
:sync: uv

```bash
uv add "annchain-anndata[scanpy]"
```
::::

::::{tab-item} Pip
:sync: pip

```bash
pip install "annchain-anndata[scanpy]"
```
::::
:::::

[pypi]: https://pypi.org/project/annchain-anndata

## Development version

Install both from GitHub in one command, so annchain-anndata does not take annchain from PyPI:

:::::{tab-set}
::::{tab-item} uv
:sync: uv

```bash
uv add git+https://github.com/theislab/annchain.git "annchain-anndata[scanpy] @ git+https://github.com/theislab/annchain-anndata.git"
```
::::

::::{tab-item} Pip
:sync: pip

```bash
pip install git+https://github.com/theislab/annchain.git "annchain-anndata[scanpy] @ git+https://github.com/theislab/annchain-anndata.git"
```
::::
:::::

The `scanpy` extra adds scanpy and scikit-learn, which `anndata:add_normalized`, `anndata:add_pca` and
`anndata:add_zscore` need; loading, writing, reshaping and labels work without it. Without annchain-anndata, annchain has
no AnnData type and no steps: `annchain list` prints nothing.

## Zarr writes

[annchain-anndata](https://github.com/theislab/annchain-anndata)’s `anndata:write` writes Zarr v3, and AnnData chooses
chunks and shards for eligible arrays, sparse matrix components included. Its `anndata:load` and `anndata:write` read
and write with the [zarrs](https://github.com/zarrs/zarrs-python) codec pipeline.

To work on annchain itself, see {doc}`contributing`.

[uv]: https://docs.astral.sh/uv/
