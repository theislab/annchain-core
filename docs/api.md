# API

## Declaring steps

```{eval-rst}
.. module:: annchain
.. currentmodule:: annchain

.. autosummary::
    :toctree: generated

    step
    implementation
    Step
    declare
    Declaration
    get_step
```

## Types

```{eval-rst}
.. currentmodule:: annchain

.. autosummary::
    :toctree: generated

    register_type
    register_form
    PathReference
    Target
```

## Fields

```{eval-rst}
.. module:: annchain.fields
.. currentmodule:: annchain.fields

.. autosummary::
    :toctree: generated

    Field
    ALL_FIELDS
    same_fields_as
    FieldHandler
    CollectionHandler
```

## Plans and chains

```{eval-rst}
.. currentmodule:: annchain

.. autosummary::
    :toctree: generated

    Plan
    PlanStep
    Chain
    PlanError
```

## AnnData

The `annchain-extra` package (theislab/annchain-extra) registers the `anndata:anndata`, `anndata:list` and
`anndata:dict` types, and these steps, through the `annchain.types` and `annchain.steps` entry points.

```{eval-rst}
.. module:: annchain_extra
.. currentmodule:: annchain_extra

.. autosummary::
    :toctree: generated

    load
    write
    select
    sort
    concat
    materialize
    add_materialized
    add_split_labels
    add_mask
    add_normalized
    add_pca
    add_zscore
    add_whitening
```
