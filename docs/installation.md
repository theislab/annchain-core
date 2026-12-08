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

annchain is not released yet; install it from GitHub. For AnnData, also install the
[annchain-extra](https://github.com/theislab/annchain-extra) plugin: it registers the AnnData type and its load, write
and analysis steps. Install both from GitHub in one command. annchain-extra depends on `annchain`, and installed alone
it would take the older `annchain` 0.1.0 from PyPI, whose API differs.

:::::{tab-set}
::::{tab-item} uv
:sync: uv

```bash
uv add git+https://github.com/theislab/annchain.git "annchain-extra[scanpy] @ git+https://github.com/theislab/annchain-extra.git"
```
::::

::::{tab-item} Pip
:sync: pip

```bash
pip install git+https://github.com/theislab/annchain.git "annchain-extra[scanpy] @ git+https://github.com/theislab/annchain-extra.git"
```
::::
:::::

The `scanpy` extra adds scanpy and scikit-learn, which `anndata:add_normalized`, `anndata:add_pca` and
`anndata:add_zscore` need; loading, writing, reshaping and labels work without it. Without annchain-extra, annchain has
no AnnData type and no steps: `annchain list` prints nothing.

## Zarr writes

[annchain-extra](https://github.com/theislab/annchain-extra)’s `anndata:write` writes Zarr v3, and AnnData chooses
chunks and shards for eligible arrays, sparse matrix components included. Its `anndata:load` and `anndata:write` read
and write with the [zarrs](https://github.com/zarrs/zarrs-python) codec pipeline.

To work on annchain itself, see {doc}`contributing`.

[uv]: https://docs.astral.sh/uv/
