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
    steps.add_normalized
    steps.add_pca
    steps.add_zscore
    steps.add_whitening
    steps.sort
    steps.select
    steps.load_anndata
    steps.materialize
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
