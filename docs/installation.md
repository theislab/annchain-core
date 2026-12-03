# Installation

annchained needs Python {{ requires_python }}.
We recommend [uv][], which installs Python for you and keeps each project’s dependencies in their own virtual environment.

<!--
## PyPI

Install the latest release from [PyPI][]:

:::::{tab-set}
::::{tab-item} uv
:sync: uv

```bash
uv add annchained
```

::::

::::{tab-item} Pip
:sync: pip

```bash
pip install annchained
```

::::
:::::

[pypi]: https://pypi.org/project/annchained
-->

## Development version

Install the latest development version from GitHub:

:::::{tab-set}
::::{tab-item} uv
:sync: uv

```bash
uv add git+https://github.com/theislab/annchained.git
```
::::

::::{tab-item} Pip
:sync: pip

```bash
pip install git+https://github.com/theislab/annchained.git
```
::::
:::::

## Zarr writes

Annchained installs zarrs and uses its codec pipeline when writing Zarr v3 outputs.
AnnData chooses chunks and shards automatically for eligible arrays, including sparse matrix components.
The [zarrs documentation](https://github.com/zarrs/zarrs-python) describes codec fallback behavior.

To work on annchained itself, see {doc}`contributing`.

[uv]: https://docs.astral.sh/uv/
