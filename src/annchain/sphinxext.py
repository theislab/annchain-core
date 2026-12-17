"""A Sphinx extension that documents steps as a plan uses them, with their contract from their declaration.

Add ``"annchain.sphinxext"`` to ``extensions`` in ``conf.py``, then document one step by its registered name, or every
installed step whose name starts with a prefix::

    .. autostep:: anndata:add_pca

    .. autosteps:: anndata:

Each step shows its docstring, its contract (the fields it reads and writes, its new outputs and its targets, each in
its own colour), how a plan gives it (its docstring's ``Examples``), and a table of its parameters.
``:annchain-step:`anndata:add_pca``` links to it. Set ``annchain_fields_doc`` to the document that explains the
type's fields, and a ``Field`` parameter's type links there.
"""

from __future__ import annotations

import inspect
import json
from collections.abc import Iterable
from importlib.metadata import version
from pathlib import Path
from typing import Any

from annchain import Step, get_step, installed_steps
from annchain.fields import SameFieldsAs

KINDS = ("read", "write", "output", "target")


def _role(kind: str, text: str) -> str:
    return f":annchain-{kind}:`{text}`"


def _entry(kind: str, e: Any) -> str:
    """A field parameter's name, or a template list as a plan writes a field: ``[varm, {out[1]}]``."""
    if isinstance(e, str):
        return _role(kind, e)
    return _role(kind, "[" + ", ".join("null" if x is None else str(x) for x in e) + "]")


def _entries(kind: str, es: Iterable[Any]) -> str:
    return " ".join(_entry(kind, e) for e in es) or "none"


def _output(name: str, cls: Any, fields: Any) -> str:
    out = _role("output", name)
    if isinstance(fields, SameFieldsAs):
        what = f"the fields it reads of ``{fields.name}``"
        if fields.drop is not None:
            what += f", except those ``{fields.drop}`` names"
        kind = cls.__name__ if cls is not None else f"of ``{fields.name}``'s type"
        return f"{out} ({kind}): {what}"
    if fields is None:
        return f"{out} ({cls.__name__}): its fields known once the step runs"
    return f"{out} ({cls.__name__}): {_entries('output', fields)}"


def contract(s: Step) -> list[str]:
    """The reST field list of what ``s`` declares: the fields it reads and writes, its new outputs and targets."""
    reads = []
    for n in s.input_names:
        if n in s.reads_all:
            reads.append(f"``{n}``: whole, holding {_entries('read', s.reads.get(n, ()))}")
        elif n in s.reads:
            reads.append(f"``{n}``: {_entries('read', s.reads[n])}")
        else:
            reads.append(f"``{n}``: whole")
    lines = [f":Reads: {'; '.join(reads)}"]
    if s.writes:
        writes = (f"``{n}``: {_entries('write', es)}" for n, es in s.writes.items())
        lines.append(f":Writes: {'; '.join(writes)}")
    if s.outputs:
        lines.append(f":New outputs: {'; '.join(_output(o, *d) for o, d in s.outputs.items())}")
    if s.targets:
        lines.append(f":Targets: {' '.join(_role('target', t) for t in s.targets)}")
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


def _type(s: Step, p: inspect.Parameter, kinds: dict[str, str], fields_doc: str | None) -> str:
    if p.name in s.targets:
        t = "path it writes"
    elif p.name in kinds:
        field = f":doc:`Field <{fields_doc}>`" if fields_doc else "``Field``"
        t = f"list[{field}]" if p.name in s.lists else field
    else:
        t = inspect.formatannotation(s._annotation(p.name))
    return f"{t} or null" if p.name in s.nullable else t


def _default(p: inspect.Parameter) -> str:
    if p.default is p.empty:
        return "required"
    return f"``{p.default if isinstance(p.default, str) else json.dumps(p.default, default=str)}``"


def step_rst(s: Step, napoleon_config: Any = None, fields_doc: str | None = None) -> list[str]:
    """The reST that documents ``s``: its docstring, contract, how a plan gives it, and its parameters.

    The docstring's ``Examples``, plan steps in YAML, show how a plan gives it; without them, a line with its required
    parameters does. ``fields_doc`` is the document a ``Field`` parameter's type links to.
    """
    from sphinx.ext.napoleon.docstring import NumpyDocstring

    rest, descriptions, examples = split_sections(inspect.getdoc(s.fn))
    params = s._params
    kinds = _kinds(s)
    given = [f"inputs: {{{', '.join(f'{n}: ...' for n in s.input_names)}}}"] if s.input_names else []
    given += [f"{p.name}: ..." for p in params if p.default is p.empty]
    body = [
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
        body += ["   * - Parameter", "     - Type", "     - Default", *(["     - Description"] if described else [])]
        for p in params:
            name = _role(kinds[p.name], p.name) if kinds.get(p.name) else f"``{p.name}``"
            body += [f"   * - {name}", f"     - {_type(s, p, kinds, fields_doc)}", f"     - {_default(p)}"]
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
