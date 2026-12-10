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
    get_step
    installed_steps
    BoundStepJSON
    BoundOutputJSON
```

## Types

```{eval-rst}
.. currentmodule:: annchain

.. autosummary::
    :toctree: generated

    register_type
    register_form
    InputPaths
    OutputPath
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
    ReadOnlyFieldHandler
    CollectionHandler
```

### Field utilities

Helpers for writing a {class}`~annchain.fields.FieldHandler`: matching fields against prefixes, as the planner does,
and formatting them for messages.

```{eval-rst}
.. module:: annchain.fields.utils
.. currentmodule:: annchain.fields.utils

.. autosummary::
    :toctree: generated

    field_is_under
    field_is_under_any
    fields_under_none
    format_field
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

AnnData’s type and steps are the [annchain-anndata](https://github.com/theislab/annchain-anndata) package, documented in
its README.
