# API

## Declaring steps

```{eval-rst}
.. module:: annchain
.. currentmodule:: annchain

.. autosummary::
    :toctree: generated

    step
    implementation
    same_as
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
    FieldAccess
    Collection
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

`annchain.anndata` registers the `anndata:anndata`, `anndata:list` and `anndata:dict` types, and these steps:

```{eval-rst}
.. module:: annchain.anndata
.. currentmodule:: annchain.anndata

.. autosummary::
    :toctree: generated

    AnnDataFieldAccess
    load
    write
    select
    sort
    concat
```

## AnnData analysis steps

The `annchain-anndata` package (theislab/annchain-anndata) adds these through the `annchain.steps` entry points.

```{eval-rst}
.. module:: annchain_anndata
.. currentmodule:: annchain_anndata

.. autosummary::
    :toctree: generated

    materialize
    add_materialized
    add_split_labels
    add_mask
    add_normalized
    add_pca
    add_zscore
    add_whitening
```
