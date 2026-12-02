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

Annchain installs zarrs and uses its codec pipeline when writing Zarr v3 outputs.
AnnData chooses chunks and shards automatically for eligible arrays, including sparse matrix components.
The [zarrs documentation](https://github.com/zarrs/zarrs-python) describes codec fallback behavior.

To work on annchain itself, see {doc}`contributing`.

[uv]: https://docs.astral.sh/uv/
