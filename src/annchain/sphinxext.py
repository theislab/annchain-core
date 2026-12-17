"""A Sphinx extension that documents steps as a plan uses them, with their contract from their declaration.

Add ``"annchain.sphinxext"`` to ``extensions`` in ``conf.py``, then document one step by its registered name, or every
installed step whose name starts with a prefix::

    .. autostep:: anndata:add_pca

    .. autosteps:: anndata:

Each step shows its signature, its docstring, its contract (per data input and its type, what it reads and writes
through each parameter and its type, its new outputs and its targets, each kind in its own colour), how a plan gives
it (its docstring's ``Examples``), and a table of its parameters. ``:annchain-step:`anndata:add_pca``` links to it.
Set ``annchain_fields_doc`` to the document that explains the type's fields, and ``Field`` in the signature links
there.
"""

from __future__ import annotations

import inspect
import json
import re
import typing
from collections.abc import Iterable
from importlib.metadata import version
from pathlib import Path
from types import NoneType, UnionType
from typing import Any

from annchain import Step, get_step, installed_steps
from annchain._step import _signature
from annchain.fields import SameFieldsAs

KINDS = ("read", "write", "output", "target")


def _role(kind: str, text: str) -> str:
    return f":annchain-{kind}:`{text}`"


def _entry(kind: str, e: Any) -> str:
    """A field parameter's name, or a template list as a plan writes a field: ``[varm, {out[1]}]``."""
    if isinstance(e, str):
        return _role(kind, e)
    return _role(kind, "[" + ", ".join("null" if x is None else str(x) for x in e) + "]")


def _format(a: Any) -> str:
    """An annotation as written, its classes without their module: ``dict[str, AnnData]``, ``int | None``."""
    if isinstance(a, str):
        return re.sub(r"\b[A-Za-z_]\w*\.(?=[A-Za-z_])", "", a)  # under `from __future__ import annotations`
    if a is None or a is NoneType:
        return "None"
    if (arg := getattr(a, "__forward_arg__", None)) is not None:
        return _format(arg)
    if typing.get_origin(a) in (typing.Union, UnionType):
        return " | ".join(map(_format, typing.get_args(a)))
    if (origin := typing.get_origin(a)) is not None:
        return f"{_format(origin)}[{', '.join(map(_format, typing.get_args(a)))}]"
    return getattr(a, "__name__", str(a))


def types_of(s: Step) -> dict[str, str]:
    """Input or parameter -> its annotation as written; a field parameter's as ``Field`` (``Field`` is a tuple)."""
    out, kinds = {}, _kinds(s)
    for p in _signature(s.fn).parameters.values():
        if p.annotation is p.empty:
            continue
        out[p.name] = _format(p.annotation)
        if not isinstance(p.annotation, str) and kinds.get(p.name, "target") != "target":
            t = "list[Field]" if p.name in s.lists else "Field"
            out[p.name] = f"{t} | None" if p.name in s.nullable else t
    return out


def signature(s: Step) -> str:
    """The Python call of ``s`` with its annotations and defaults, without a return type."""
    types, parts = types_of(s), []
    for p in _signature(s.fn).parameters.values():
        if p.kind is p.KEYWORD_ONLY and "*" not in parts:
            parts.append("*")
        part = f"{p.name}: {types[p.name]}" if p.name in types else p.name
        parts.append(part if p.default is p.empty else f"{part} = {p.default!r}")
    return f"{s.fn.__name__}({', '.join(parts)})"


def contract(s: Step) -> list[str]:
    """A reST list of what ``s`` declares, with types: per input what it reads and writes, its new outputs and targets."""
    types = types_of(s)

    def chips(kind: str, es: Iterable[Any]) -> str:
        return " ".join(
            _role(kind, f"{e}: {types[e]}") if isinstance(e, str) and e in types else _entry(kind, e) for e in es
        )

    lines = []
    for n in s.input_names:
        given = f"``{n}: {types[n]}``" if n in types else f"``{n}``"
        if n in s.reads_all:
            reads = f"reads it whole, holding {chips('read', s.reads.get(n, ()))}"
        elif n in s.reads:
            reads = f"reads {chips('read', s.reads[n])}"
        else:
            reads = "reads it whole"
        writes = f"; writes {chips('write', s.writes[n])}" if n in s.writes else ""
        lines.append(f"- {given} {reads}{writes}")
    for o, (cls, fields) in s.outputs.items():
        if isinstance(fields, SameFieldsAs):
            kind = _format(cls) if cls is not None else types.get(fields.name, f"{fields.name}'s type")
            what = f"with the fields it reads of ``{fields.name}``"
            if fields.drop is not None:
                what += f", except those ``{fields.drop}`` names"
        else:
            kind = _format(cls)
            what = "its fields known once the step runs" if fields is None else f"holding {chips('output', fields)}"
        lines.append(f"- makes {_role('output', f'{o}: {kind}')} {what}")
    lines += [f"- writes the path {_role('target', f'{t}: {types[t]}')}" for t in s.targets]
    return lines


def _is_header(lines: list[str], i: int) -> bool:
    return i + 1 < len(lines) and lines[i].strip() != "" and set(lines[i + 1].strip()) == {"-"}


def split_sections(doc: str | None) -> tuple[list[str], dict[str, str], list[str]]:
    """A NumPy-style docstring's other lines, its ``Parameters`` as name -> description, and its ``Examples`` lines."""
    lines = inspect.cleandoc(doc or "").splitlines()
    rest: list[str] = []
    params: dict[str, str] = {}
    examples: list[str] = []
    i = 0
    while i < len(lines):
        if lines[i].strip() not in {"Parameters", "Examples"} or not _is_header(lines, i):
            rest.append(lines[i])
            i += 1
            continue
        section, i = lines[i].strip(), i + 2
        names: list[str] = []
        while i < len(lines) and not _is_header(lines, i):
            line = lines[i]
            if section == "Examples":
                examples.append(line)
            elif line.strip() and not line[0].isspace():
                names = [n.strip() for n in line.split(" : ")[0].split(",")]
                params.update(dict.fromkeys(names, ""))
            elif line.strip():
                for n in names:
                    params[n] = f"{params[n]} {line.strip()}".strip()
            i += 1
    return rest, params, inspect.cleandoc("\n".join(examples)).splitlines()


def _kinds(s: Step) -> dict[str, str]:
    """Parameter -> the kind of field it names (read, write, output) or target, for its colour."""
    kinds = dict.fromkeys(s.typed_as_fields, "")
    for kind, given in (("read", s.reads.values()), ("write", s.writes.values())):
        kinds |= {e: kind for es in given for e in es if isinstance(e, str)}
    kinds |= {
        e: "output" for _, fs in s.outputs.values() if isinstance(fs, list | tuple) for e in fs if isinstance(e, str)
    }
    return kinds | dict.fromkeys(s.targets, "target")


def _default(p: inspect.Parameter) -> str:
    if p.default is p.empty:
        return "required"
    return f"``{p.default if isinstance(p.default, str) else json.dumps(p.default, default=str)}``"


def step_rst(s: Step, napoleon_config: Any = None, fields_doc: str | None = None) -> list[str]:
    """The reST that documents ``s``: its docstring, contract, how a plan gives it, and its parameters.

    The docstring's ``Examples``, plan steps in YAML, show how a plan gives it; without them, a line with its required
    parameters does. ``fields_doc`` is the document ``Field`` in the signature links to.
    """
    from sphinx.ext.napoleon.docstring import NumpyDocstring

    rest, descriptions, examples = split_sections(inspect.getdoc(s.fn))
    params = s._params
    kinds = _kinds(s)
    given = [f"inputs: {{{', '.join(f'{n}: ...' for n in s.input_names)}}}"] if s.input_names else []
    given += [f"{p.name}: ..." for p in params if p.default is p.empty]
    sig = signature(s).replace("\\", "\\\\").replace("*", "\\*")
    if fields_doc:
        sig = re.sub(r"\bField\b", f":doc:`Field <{fields_doc}>`", sig)
    body = [
        ".. parsed-literal::",
        "   :class: annchain-signature",
        "",
        f"   {sig}",
        "",
        *str(NumpyDocstring(rest, napoleon_config, what="function")).splitlines(),
        "",
        ".. rubric:: Contract",
        "",
        *contract(s),
        "",
        ".. rubric:: In a plan",
        "",
        ".. code-block:: yaml",
        "",
        *(
            f"   {line}" if line else ""
            for line in examples or [f'- {{step: "{s.name}"{"".join(", " + g for g in given)}}}']
        ),
        "",
    ]
    if params:
        described = any(descriptions.get(p.name) for p in params)
        body += [
            ".. rubric:: Parameters",
            "",
            ".. list-table::",
            "   :header-rows: 1",
            "   :class: annchain-params",
            "",
        ]
        body += ["   * - Parameter", "     - Default", *(["     - Description"] if described else [])]
        for p in params:
            name = _role(kinds[p.name], p.name) if kinds.get(p.name) else f"``{p.name}``"
            body += [f"   * - {name}", f"     - {_default(p)}"]
            body += [f"     - {descriptions.get(p.name, '')}"] if described else []
        body.append("")
    return [f".. annchain-step:: {s.name}", "", *(f"   {line}" if line else "" for line in body)]


def setup(app) -> dict[str, Any]:
    """Add the ``autostep`` and ``autosteps`` directives and the colours of a contract."""
    from docutils.parsers.rst import roles  # type: ignore[import-untyped]
    from sphinx.util.docutils import SphinxDirective

    class AutoStep(SphinxDirective):
        """Document the step named by the argument."""

        required_arguments = 1

        def names(self) -> list[str]:
            return [self.arguments[0]]

        def run(self):
            if not (names := self.names()):
                raise self.error(f"no installed step's name starts with {self.arguments[0]!r}")
            config = self.config if hasattr(self.config, "napoleon_use_param") else None
            fields_doc = self.config.annchain_fields_doc
            rst = (line for n in names for line in step_rst(get_step(n), config, fields_doc))
            return self.parse_text_to_nodes("\n".join(rst))

    class AutoSteps(AutoStep):
        """Document every installed step whose name starts with the argument, such as ``anndata:``."""

        def names(self) -> list[str]:
            return sorted(n for n in installed_steps() if n.startswith(self.arguments[0]))

    app.add_config_value("annchain_fields_doc", None, "env", types=frozenset({str, type(None)}))
    app.add_object_type("annchain-step", "annchain-step", objname="annchain step", indextemplate="pair: %s; step")
    app.add_directive("autostep", AutoStep)
    app.add_directive("autosteps", AutoSteps)
    for kind in KINDS:
        name = f"annchain-{kind}"
        app.add_role(name, roles.CustomRole(name, roles.code_role, {"class": ["annchain-field", name]}))
    app.connect("builder-inited", _add_css)
    return {"version": version("annchain"), "parallel_read_safe": True}


def _add_css(app) -> None:
    app.config.html_static_path.append(str(Path(__file__).parent / "_static"))
    app.add_css_file("annchain-steps.css")
