# API

## Steps

```{eval-rst}
.. module:: annchain.steps
.. currentmodule:: annchain

.. autosummary::
    :toctree: generated

    steps.add_split_labels
    steps.add_mask
    steps.add_materialized
    steps.sort
    steps.select
    steps.load_anndata
    steps.materialize
```

## Scanpy-like steps

The `annchain-scanpy` plugin, in `plugins/annchain-scanpy`, registers these through the `annchain.steps` entry
points.

```{eval-rst}
.. module:: annchain_scanpy
.. currentmodule:: annchain_scanpy

.. autosummary::
    :toctree: generated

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
