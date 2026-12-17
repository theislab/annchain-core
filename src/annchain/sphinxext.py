"""A Sphinx extension that documents steps as a plan uses them, with their contract from their declaration.

Add ``"annchain.sphinxext"`` to ``extensions`` in ``conf.py``, then document a step by its registered name, or every
installed step a pattern matches::

    .. autostep:: anndata:add_pca

    .. autostep:: anndata:*

Each step shows its signature, its docstring, its contract (what it reads and writes through each data input, its new
outputs and its targets, each kind in its own colour) and how a plan gives it (its docstring's ``Examples``).
``:annchain-step:`anndata:add_pca``` links to it.
"""

from __future__ import annotations

import inspect
import re
from collections.abc import Iterable
from fnmatch import fnmatch
from importlib.metadata import version
from pathlib import Path
from typing import Any

import yaml
from docutils.parsers.rst import roles  # type: ignore[import-untyped]
from sphinx.ext.napoleon import Config
from sphinx.ext.napoleon.docstring import NumpyDocstring
from sphinx.util.docutils import SphinxDirective

from annchain import Step, get_step, installed_steps
from annchain._step import _signature
from annchain.fields import SameFieldsAs

_NAPOLEON = Config(napoleon_use_param=False)


def _role(kind: str, text: str) -> str:
    return f":annchain-{kind}:`{text}`"


def _entry(kind: str, e: Any) -> str:
    """A field parameter's name, or a template list as a plan writes a field: ``[varm, {out[1]}]``."""
    if isinstance(e, str):
        return _role(kind, e)
    return _role(kind, "[" + ", ".join("null" if x is None else str(x) for x in e) + "]")


def _format(a: Any) -> str:
    """An annotation as written, its classes without their module: ``dict[str, AnnData]``, ``Literal['a', 'b']``."""
    return re.sub(r"\b[A-Za-z_]\w*\.(?=[A-Za-z_])", "", a if isinstance(a, str) else inspect.formatannotation(a))


def _call(s: Step) -> str:
    """The Python call of ``s`` with its annotations and defaults, without a return type."""
    parts: list[str] = []
    for p in _signature(s.fn).parameters.values():
        if p.kind is p.KEYWORD_ONLY and "*" not in parts:
            parts.append("*")
        part = p.name if p.annotation is p.empty else f"{p.name}: {_format(p.annotation)}"
        parts.append(part if p.default is p.empty else f"{part} = {p.default!r}")
    return f"{s.fn.__name__}({', '.join(parts)})"


def _contract(s: Step) -> list[str]:
    """A reST list of what ``s`` declares: per input what it reads and writes, its new outputs and its targets."""

    def chips(kind: str, es: Iterable[Any]) -> str:
        return " ".join(_entry(kind, e) for e in es)

    lines = []
    for n in s.input_names:
        if n in s.reads_all:
            reads = f"reads it whole, holding {chips('read', s.reads.get(n, ()))}"
        elif n in s.reads:
            reads = f"reads {chips('read', s.reads[n])}"
        else:
            reads = "reads it whole"
        writes = f"; writes {chips('write', s.writes[n])}" if n in s.writes else ""
        lines.append(f"- ``{n}`` {reads}{writes}")
    annotations = {p.name: p.annotation for p in _signature(s.fn).parameters.values()}
    for o, (cls, fields) in s.outputs.items():
        if isinstance(fields, SameFieldsAs):
            cls = cls if cls is not None else annotations[fields.name]
            what = f"with the fields it reads of ``{fields.name}``"
            if fields.drop is not None:
                what += f", except those ``{fields.drop}`` names"
        else:
            what = "its fields known once the step runs" if fields is None else f"holding {chips('output', fields)}"
        lines.append(f"- makes {_role('output', f'{o}: {_format(cls)}')} {what}")
    lines += [f"- writes the path {_role('target', t)}" for t in s.targets]
    return lines


def _examples(doc: str | None) -> tuple[list[str], list[str]]:
    """A NumPy-style docstring without its ``Examples`` if they are plan steps in YAML, and those steps' lines."""
    lines = inspect.cleandoc(doc or "").splitlines()
    for i, line in enumerate(lines[:-1]):
        if line.strip() == "Examples" and set(lines[i + 1].strip()) == {"-"}:
            end = next((j for j in range(i + 2, len(lines) - 1) if set(lines[j + 1].strip()) == {"-"}), len(lines))
            examples = inspect.cleandoc("\n".join(lines[i + 2 : end])).splitlines()
            try:
                steps = yaml.safe_load("\n".join(examples))
            except yaml.YAMLError:
                break
            if isinstance(steps, list) and all(isinstance(e, dict) and "step" in e for e in steps):
                return lines[:i] + lines[end:], examples
            break
    return lines, []


def step_rst(s: Step) -> list[str]:
    """The reST that documents ``s``: its signature, docstring, contract, and how a plan gives it.

    The docstring's ``Examples``, plan steps in YAML, show how a plan gives it; without them, a line with its required
    parameters does. Other ``Examples``, such as doctests, stay in the docstring. ``Parameters`` render as a list, since
    a step is not a Python object whose ``:param:`` fields Sphinx would turn into one.
    """
    rest, examples = _examples(inspect.getdoc(s.fn))
    if not examples:
        given = [f"inputs: {{{', '.join(f'{n}: ...' for n in s.input_names)}}}"] if s.input_names else []
        given += [f"{p.name}: ..." for p in s._params if p.default is p.empty]
        examples = [f'- {{step: "{s.name}"{"".join(", " + g for g in given)}}}']
    body = [
        ".. code-block:: python",
        "   :class: annchain-signature",
        "",
        f"   {_call(s)}",
        "",
        *str(NumpyDocstring(rest, _NAPOLEON, what="function")).splitlines(),  # type: ignore[arg-type]  # as napoleon documents
        "",
        ".. rubric:: Contract",
        "",
        *_contract(s),
        "",
        ".. rubric:: In a plan",
        "",
        ".. code-block:: yaml",
        "",
        *(f"   {line}" if line else "" for line in examples),
        "",
    ]
    return [f".. annchain-step:: {s.name}", "", *(f"   {line}" if line else "" for line in body)]


class AutoStep(SphinxDirective):
    """Document the step the argument names, or every installed step it matches as a pattern: ``anndata:*``."""

    required_arguments = 1

    def run(self):
        """The steps' reST, parsed."""
        pattern = self.arguments[0]
        names = sorted(n for n in installed_steps() if fnmatch(n, pattern))
        if not names:
            raise self.error(f"no installed step is {pattern!r}")
        return self.parse_text_to_nodes("\n".join(line for n in names for line in step_rst(get_step(n))))


def setup(app) -> dict[str, Any]:
    """Add the ``autostep`` directive, the ``annchain-step`` role and the colours of a contract."""
    app.add_object_type("annchain-step", "annchain-step", objname="annchain step", indextemplate="pair: %s; step")
    app.add_directive("autostep", AutoStep)
    for kind in ("read", "write", "output", "target"):
        name = f"annchain-{kind}"
        app.add_role(name, roles.CustomRole(name, roles.code_role, {"class": ["annchain-field", name]}))
    app.connect("builder-inited", _add_css)
    return {"version": version("annchain"), "parallel_read_safe": True}


def _add_css(app) -> None:
    app.config.html_static_path.append(str(Path(__file__).parent / "_static"))
    app.add_css_file("annchain-steps.css")
