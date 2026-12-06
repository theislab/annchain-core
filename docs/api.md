# API

## Steps

```{eval-rst}
.. module:: annchain.steps
.. currentmodule:: annchain

.. autosummary::
    :toctree: generated

    steps.open_zarr
```

## AnnData steps

The `annchain-anndata` package (theislab/annchain-anndata) registers these through the `annchain.steps` entry points.

```{eval-rst}
.. module:: annchain_anndata
.. currentmodule:: annchain_anndata

.. autosummary::
    :toctree: generated

    add_split_labels
    add_mask
    add_materialized
    sort
    select
    load_anndata
    materialize
    add_normalized
    add_pca
    add_zscore
    add_whitening
```

## Declaring steps

```{eval-rst}
.. currentmodule:: annchain

.. autosummary::
    :toctree: generated

    step
    anndata
    dataframe
    typed
    register_type
    register_implementation
    implementation
    same_as
    declare
    Declaration
    get_step
```

## Chains

```{eval-rst}
.. currentmodule:: annchain

.. autosummary::
    :toctree: generated

    Plan
    PlanStep
    Target
    Chain
    PlanError
```

## Stores

```{eval-rst}
.. currentmodule:: annchain

.. autosummary::
    :toctree: generated

    View
    open_view
    run_step
```
