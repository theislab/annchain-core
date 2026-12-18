"""A Sphinx extension that documents steps as a plan uses them, with their contract from their declaration.

Add ``"annchain_core.sphinxext"`` to ``extensions`` in ``conf.py``, then document a step by its registered name, or every
installed step a pattern matches::

    .. autostep:: anndata:add_pca

    .. autostep:: anndata:*

Each step shows its signature, the fields it reads, writes and makes (from its ``@step`` declaration, as its body
indexes them: ``adata[A.varm[out[1]]]``), its docstring and how a plan gives it (its docstring's ``Examples``). ``:annchain-step:`anndata:add_pca``` links to it.
"""

from __future__ import annotations

import inspect
import re
from fnmatch import fnmatch
from importlib.metadata import version
from pathlib import Path
from typing import Any

import yaml
from docutils.parsers.rst import roles  # type: ignore[import-untyped]
from sphinx.domains.std import GenericObject
from sphinx.ext.napoleon import Config
from sphinx.ext.napoleon.docstring import NumpyDocstring
from sphinx.util import logging
from sphinx.util.docutils import SphinxDirective

from annchain_core import Step, get_step, installed_steps
from annchain_core._step import _signature
from annchain_core._types import type_of
from annchain_core.fields import SameFieldsAs

_NAPOLEON = Config(napoleon_use_param=False)
_WIDTH = 88
"""Where a signature or a declaration's line breaks into one item per line."""
logger = logging.getLogger(__name__)


def _role(kind: str, text: str) -> str:
    return f":annchain-{kind}:`{text}`"


def _format(a: Any) -> str:
    """An annotation as written, its classes without their module: ``dict[str, AnnData]``, ``Literal['a', 'b']``."""
    return re.sub(r"\b[A-Za-z_]\w*\.(?=[A-Za-z_])", "", a if isinstance(a, str) else inspect.formatannotation(a))


def _call(s: Step) -> str:
    """The Python call of ``s`` with its annotations and defaults, one parameter a line if it is long."""
    parts: list[str] = []
    for p in _signature(s.fn).parameters.values():
        if p.kind is p.KEYWORD_ONLY and "*" not in parts:
            parts.append("*")
        part = p.name if p.annotation is p.empty else f"{p.name}: {_format(p.annotation)}"
        parts.append(part if p.default is p.empty else f"{part} = {p.default!r}")
    one_line = f"{s.fn.__name__}({', '.join(parts)})"
    return one_line if len(one_line) <= _WIDTH else "\n".join([f"{s.fn.__name__}(", *(f"    {p}," for p in parts), ")"])


_REF = re.compile(r"(\{?)\{(\w+)([^}]*)\}(\}?)")
"""A template's reference to a parameter: ``{out[1]}`` is ``out`` and ``[1]``; ``{{key}}`` keeps one pair of braces."""


def _pieces(*parts: tuple[str, str]) -> str:
    """Inline code pieces joined without spaces, each ``(kind, text)`` in its role: one field as a reader sees it."""
    return "\\ ".join(_role(kind, text) for kind, text in parts if text)


def _kind(s: Step, param: str) -> str:
    """The colour of parameter ``param`` of ``s``: the kind of field it names, wherever it shows."""
    for kind, given in (("write", s.writes), ("read", s.reads)):
        if any(param in es for es in given.values()):
            return kind
    if any(isinstance(fs, list | tuple) and param in fs for _, fs in s.outputs.values()):
        return "output"
    return "param"


def _template(s: Step, text: str) -> list[tuple[str, str]]:
    """``text`` with each ``{param[...]}`` in it as the parameter in its colour, and its index, lighter."""
    parts: list[tuple[str, str]] = []
    at = 0
    for m in _REF.finditer(text):
        kind = _kind(s, m[2])
        parts += [("acc", text[at : m.start()] + m[1]), (kind, m[2]), (f"{kind}-index", m[3]), ("acc", m[4])]
        at = m.end()
    return [*parts, ("acc", text[at:])]


def _key(e: Any) -> str:
    """Field ``e`` of a declaration as a plan writes it: ``out``, ``[varm, {out[1]}]``."""
    return e if isinstance(e, str) else "[" + ", ".join("null" if x is None else str(x) for x in e) + "]"


def _field(s: Step, n: str, e: Any) -> str:
    """Field ``e`` of input ``n`` as the step's body reads it: ``adata[out]``, ``adata[A.varm[out[1]]]``.

    A field built from a template is written in its type's notation, the repr of what the type's handler parses it to,
    when that is not a plain path; else as a plan writes it, ``[varm, out[1]]``.
    """
    if isinstance(e, str):
        return _pieces(("acc", f"{n}["), (_kind(s, e), e), ("acc", "]"))
    refs = [m[0] for x in e if isinstance(x, str) for m in _REF.finditer(x)]
    sentinels = {f"__annchain{i}__": ref for i, ref in enumerate(refs)}
    path = list(e)
    for sentinel, ref in sentinels.items():
        path = [x.replace(ref, sentinel, 1) if isinstance(x, str) and ref in x else x for x in path]
    try:
        parsed = type_of(s.inputs[n]).handler.parse(path)  # type: ignore[union-attr]  # s.reads and s.writes name typed inputs
    except Exception:  # noqa: BLE001  # a type that can't parse the template: written as a plan writes it
        parsed = None
    if parsed is None or isinstance(parsed, list | tuple):
        text = _key(e)
    else:
        text = repr(parsed)
        for sentinel, ref in sentinels.items():  # a key that is a reference, whole: A.varm[out[1]]
            text = re.sub(rf"(['\"]){sentinel}\1", ref.replace("\\", r"\\"), text)
        text = re.sub(r"(['\"])([^'\"]*__annchain\d+__[^'\"]*)\1", r"f\1\2\1", text)  # part of a key: an f-string
        for sentinel, ref in sentinels.items():
            text = text.replace(sentinel, "{" + ref + "}")
    return _pieces(("acc", f"{n}["), *_template(s, text), ("acc", "]"))


def _io(s: Step) -> list[str]:
    """What ``s`` reads, writes and makes, a list each, every field as its body reads it."""
    reads = [f"every field of ``{n}``" for n in s.reads_all]
    reads += [_field(s, n, e) for n, es in s.reads.items() for e in es]
    writes = [_field(s, n, e) for n, es in s.writes.items() for e in es]
    made = []
    for o, (cls, fields) in s.outputs.items():
        name = _role("output", o)
        if isinstance(fields, SameFieldsAs):
            cls = cls if cls is not None else s.inputs[fields.name]
            except_ = f", except those {_role('read', fields.drop)} names" if fields.drop else ""
            made.append(f"{name} (``{_format(cls)}``) with the fields it reads of ``{fields.name}``{except_}")
        elif fields is None:
            made.append(f"{name} (``{_format(cls)}``), its fields known once the step runs")
        else:
            made.append(f"{name} (``{_format(cls)}``) holding {', '.join(_field(s, o, e) for e in fields)}")
    lines: list[str] = []
    for title, items in (("Reads", reads), ("Writes", writes), ("Makes", made)):
        if items:
            lines += [f".. rubric:: {title}", "", *(f"- {i}" for i in items), ""]
    return lines


def _examples(doc: str | None, name: str) -> tuple[list[str], list[str]]:
    """A NumPy-style docstring without its ``Examples`` if they are plan steps in YAML, and those steps, block style.

    ``Examples`` that start like a list but are not plan steps are left in the docstring with a warning; others, such
    as doctests, stay without one.
    """
    lines = inspect.cleandoc(doc or "").splitlines()
    for i, line in enumerate(lines[:-1]):
        if line.strip() == "Examples" and set(lines[i + 1].strip()) == {"-"}:
            end = next((j for j in range(i + 2, len(lines) - 1) if set(lines[j + 1].strip()) == {"-"}), len(lines))
            text = inspect.cleandoc("\n".join(lines[i + 2 : end]))
            try:
                steps = yaml.safe_load(text)
            except yaml.YAMLError:
                steps = None
            if isinstance(steps, list) and all(isinstance(e, dict) and "step" in e for e in steps):
                return lines[:i] + lines[end:], _yaml(steps)
            if text.startswith("- "):
                logger.warning("%s: its Examples look like a list but are not plan steps in YAML", name)
            break
    return lines, []


def _yaml(steps: list[dict]) -> list[str]:
    """Plan steps in block style, each field a flow list: ``use: [layers, null]``."""
    return yaml.safe_dump(steps, sort_keys=False, default_flow_style=None, width=_WIDTH).splitlines()


def step_rst(s: Step) -> list[str]:
    """The reST that documents ``s``: its signature, the fields it reads, writes and makes, docstring and plan steps.

    The docstring's ``Examples``, plan steps in YAML, show how a plan gives it; without them, a step with its inputs and
    required parameters as ``<placeholders>`` does. Other ``Examples``, such as doctests, stay in the docstring.
    ``Parameters`` render as a list, since a step is not a Python object whose ``:param:`` fields Sphinx would turn into
    one.
    """
    rest, examples = _examples(inspect.getdoc(s.fn), s.name)
    if not examples:
        placeholder: dict[str, Any] = {"step": s.name}
        if s.input_names:
            placeholder["inputs"] = {n: f"<{n}>" for n in s.input_names}
        placeholder |= {p.name: f"<{p.name}>" for p in s._params if p.default is p.empty}
        examples = _yaml([placeholder])
    body = [
        ".. code-block:: python",
        "   :class: annchain-signature",
        "",
        *(f"   {line}" for line in _call(s).splitlines()),
        "",
        *_io(s),
        *str(NumpyDocstring(rest, _NAPOLEON, what="function")).splitlines(),  # type: ignore[arg-type]  # as napoleon documents
        "",
        ".. rubric:: In a plan",
        "",
        ".. code-block:: yaml",
        "",
        *(f"   {line}" if line else "" for line in examples),
        "",
    ]
    return [
        f".. annchain-step:: {s.name}",
        "",
        *(f"   {line}" if line else "" for line in "\n".join(body).splitlines()),
    ]


class _StepObject(GenericObject):
    """A step's entry: its name, in the index and in the page's table of contents."""

    indextemplate = "pair: %s; step"

    def _object_hierarchy_parts(self, sig_node) -> tuple[str, ...]:
        return (sig_node.astext(),)

    def _toc_entry_name(self, sig_node) -> str:
        return sig_node.astext()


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
    """Add the ``autostep`` directive, the ``annchain-step`` role and the colours of a declaration."""
    app.add_object_type("annchain-step", "annchain-step", objname="annchain step", indextemplate="pair: %s; step")
    app.add_directive_to_domain("std", "annchain-step", _StepObject, override=True)
    app.add_directive("autostep", AutoStep)
    for kind in ("read", "write", "output", "param", "read-index", "write-index", "output-index", "param-index", "acc"):
        name = f"annchain-{kind}"
        app.add_role(name, roles.CustomRole(name, roles.code_role, {"class": ["annchain-field", name]}))
    app.connect("builder-inited", _add_css)
    return {"version": version("annchain-core"), "parallel_read_safe": True}


def _add_css(app) -> None:
    app.config.html_static_path.append(str(Path(__file__).parent / "_static"))
    app.add_css_file("annchain-steps.css")
