"""Chained steps on AnnData and DataFrames that declare the fields they read and write, and write only those.

See ``docs/design.md``.
"""

from annchained import steps
from annchained._fields import X
from annchained._io import View, open_view
from annchained._plan import Chain, Plan, PlanError, PlanStep, Target
from annchained._run import run_step
from annchained._step import ALL, Declaration, anndata, dataframe, declare, get_step, same_as, step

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
