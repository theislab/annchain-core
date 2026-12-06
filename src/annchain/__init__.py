"""Chained steps on AnnData and DataFrames that declare the fields they read and write, and write only those.

See ``docs/design.md``.
"""

from annchain import steps
from annchain._fields import X
from annchain._io import View, open_view
from annchain._plan import Chain, Plan, PlanError, PlanStep, Target
from annchain._run import run_step
from annchain._step import (
    ALL,
    Declaration,
    anndata,
    dataframe,
    declare,
    get_step,
    implementation,
    port,
    register_implementation,
    same_as,
    step,
    typed,
)
from annchain.types import register_type

__all__ = [
    "ALL",
    "Chain",
    "Declaration",
    "Plan",
    "PlanError",
    "PlanStep",
    "Target",
    "View",
    "X",
    "anndata",
    "dataframe",
    "declare",
    "get_step",
    "implementation",
    "open_view",
    "port",
    "register_implementation",
    "register_type",
    "run_step",
    "same_as",
    "step",
    "steps",
    "typed",
]
