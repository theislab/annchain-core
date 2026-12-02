"""Chained steps on AnnData and DataFrames that declare the fields they read and write, and write only those.

See ``docs/design.md``.
"""

from annchain import steps
from annchain._fields import X
from annchain._io import View, open_view
from annchain._plan import Chain, Plan, PlanError, PlanStep, Target
from annchain._run import run_step
from annchain._step import ALL, Declaration, anndata, dataframe, declare, get_step, same_as, step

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
    "open_view",
    "run_step",
    "same_as",
    "step",
    "steps",
]
