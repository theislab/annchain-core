"""Chained steps that declare the fields they read and write.

See ``docs/design.md``.
"""

from annchain import steps
from annchain._plan import Chain, Plan, PlanError, PlanStep
from annchain._step import Declaration, Step, declare, get_step, implementation, same_as, step
from annchain.types import ALL, ANY, Collection, Fields, PathReference, Target, register_form, register_type

__all__ = [
    "ALL",
    "ANY",
    "Chain",
    "Collection",
    "Declaration",
    "Fields",
    "PathReference",
    "Plan",
    "PlanError",
    "PlanStep",
    "Step",
    "Target",
    "declare",
    "get_step",
    "implementation",
    "register_form",
    "register_type",
    "same_as",
    "step",
    "steps",
]
