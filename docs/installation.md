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

## Optional Zarr codec pipeline

Install the Rust codec pipeline with `pip install 'annchain[zarrs] @ git+https://github.com/theislab/annchain.git'`.
Enable it for a run using Zarr’s configuration:

```python
import zarr
from annchain import Plan

with zarr.config.set({"codec_pipeline.path": "zarrs.ZarrsCodecPipeline"}):
    Plan.load("prep.yml").run()
```

The [zarrs documentation](https://github.com/zarrs/zarrs-python) lists supported stores, codecs, and fallback behavior.
Measure with your store layout and filesystem before choosing a pipeline for production.

To work on annchain itself, see {doc}`contributing`.

[uv]: https://docs.astral.sh/uv/
