"""A Sphinx extension that documents steps with their contract, from their declaration.

Add ``"annchain.sphinxext"`` to ``extensions`` in ``conf.py``. A step documented with ``autofunction``, ``automodule``
or ``autosummary`` then shows its signature and docstring like a function, followed by its registered name and the
fields it reads and writes, its new outputs and its targets, so a docstring need not repeat them.
"""

from __future__ import annotations

from collections.abc import Iterable
from importlib.metadata import version
from typing import Any

from annchain import Step
from annchain.fields import SameFieldsAs


def _code(s: Any) -> str:
    return f"``{s}``"


def _entry(e: Any) -> str:
    """A field parameter's name, or a template list as a plan writes a field: ``[varm, {out[1]}]``."""
    if isinstance(e, str):
        return _code(e)
    return _code("[" + ", ".join("null" if x is None else str(x) for x in e) + "]")


def _entries(es: Iterable[Any]) -> str:
    return ", ".join(map(_entry, es)) or "none"


def _output(cls: Any, fields: Any) -> str:
    if isinstance(fields, SameFieldsAs):
        what = f"the fields it reads of {_code(fields.name)}"
        if fields.drop is not None:
            what += f", except those {_code(fields.drop)} names"
        return f"{_code(cls.__name__)} with {what}" if cls is not None else f"of {_code(fields.name)}'s type, {what}"
    if fields is None:
        return f"{_code(cls.__name__)}, its fields known once the step runs"
    return f"{_code(cls.__name__)} with exactly {_entries(fields)}"


def contract(s: Step) -> list[str]:
    """The reST lines stating what ``s`` declares: its name, reads, writes, new outputs and targets."""
    reads = []
    for n in s.input_names:
        if n in s.reads_all:
            reads.append(f"{_code(n)}: whole, holding {_entries(s.reads.get(n, ()))}")
        elif n in s.reads:
            reads.append(f"{_code(n)}: {_entries(s.reads[n])}")
        else:
            reads.append(f"{_code(n)}: whole")
    lines = ["", ".. rubric:: Contract", "", f":Step: {_code(s.name)}", f":Reads: {'; '.join(reads)}"]
    if s.writes:
        lines.append(f":Writes: {'; '.join(f'{_code(n)}: {_entries(es)}' for n, es in s.writes.items())}")
    if s.outputs:
        lines.append(f":New outputs: {'; '.join(f'{_code(o)}: {_output(*d)}' for o, d in s.outputs.items())}")
    if s.targets:
        lines.append(f":Targets: {', '.join(map(_code, s.targets))}")
    return [*lines, ""]


def _add_contract(_app, _what, _name, obj, _options, lines: list[str]) -> None:
    if isinstance(obj, Step):
        lines.extend(contract(obj))


def setup(app) -> dict[str, Any]:
    """Add each step's contract to its docstring."""
    app.setup_extension("sphinx.ext.autodoc")
    app.connect("autodoc-process-docstring", _add_contract)
    return {"version": version("annchain"), "parallel_read_safe": True}
