# API

## Declaring steps

```{eval-rst}
.. module:: annchain_core
.. currentmodule:: annchain_core

.. autosummary::
    :toctree: generated

    step
    Step
    get_step
    installed_steps
    BoundStep
    BoundStepJSON
    BoundOutputJSON
```

## Types

```{eval-rst}
.. currentmodule:: annchain_core

.. autosummary::
    :toctree: generated

    register_type
    InputPaths
    OutputPath
```

## Fields

```{eval-rst}
.. module:: annchain_core.fields
.. currentmodule:: annchain_core.fields

.. autosummary::
    :toctree: generated

    SameFieldsAs
    FieldHandler
    ReadOnlyFieldHandler
```

### Field utilities

Helpers for writing a {class}`~annchain_core.fields.FieldHandler`: matching fields against prefixes, as the planner does,
and formatting them for messages.

```{eval-rst}
.. module:: annchain_core.fields.utils
.. currentmodule:: annchain_core.fields.utils

.. autosummary::
    :toctree: generated

    field_is_under
    field_is_under_any
    fields_under_none
    format_field
```

## Plans and chains

```{eval-rst}
.. currentmodule:: annchain_core

.. autosummary::
    :toctree: generated

    Plan
    PlanStep
    Chain
    PlanError
```

## AnnData

AnnData’s type and steps are the [annchain](https://github.com/theislab/annchain) package, documented in
its README.
