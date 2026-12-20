from typing import Literal

import frames
from sphinx.cmd.build import build_main
from toy import Bag, load

from annchain_core import OutputPath, register_type, step
from annchain_core.fields import SameFieldsAs
from annchain_core.sphinxext import step_rst


@step(
    "tests:contract",
    reads={"bag": ["src", ["m", "{out[0]}"]], "other": ["src"]},
    writes={"bag": ["out", ["layers", None]]},
    outputs={"fitted": (Bag, ["src"]), "later": Bag, "kept": SameFieldsAs("other", drop="drop")},
    reads_all=("other",),
)
def full(
    bag: Bag, other: Bag, opaque: int, *, src: tuple, out: tuple, drop: list[tuple], target: OutputPath | None = None
):
    """Declares one of everything."""


@step("tests:docs", reads={"bag": ["src"]})
def documented(bag: Bag, *, src: tuple, flavor: Literal["a", "b"] = "a", sep: str = ""):
    """A step whose docstring a plain Sphinx build must take.

    Parameters
    ----------
    flavor
        Which one:

        - ``a``, the first;
        - ``b``, the second.

    Examples
    --------
    >>> documented(Bag({}), src=("x",))
    """


class Box(dict):
    """A type whose fields are objects that print as ``B.slot['key']``, as AnnData's print as ``A.varm['key']``."""


class Ref:
    def __init__(self, path):
        self.p = tuple(path)

    def __repr__(self) -> str:
        return f"B.{self.p[0]}[{self.p[1]!r}]"


class BoxHandler:
    field_types = (Ref,)

    def parse(self, f):
        return f if isinstance(f, Ref) else Ref(f)

    def path(self, f):
        return f.p

    def fields(self, value):
        return value.keys()

    def select(self, value, fields):
        return Box({k: v for k, v in value.items() if fields is None or any(k[: len(f)] == f for f in fields)})

    def put(self, value, field, element):
        value[field] = element


register_type(Box, name="tests:sphinx-box", handler=BoxHandler())


@step("tests:accessors", reads={"box": ["use"]}, writes={"box": ["out", ["m", "{out[1]}"], ["u", "{use[1]}_{key}"]]})
def accessors(box: Box, *, use: Ref, out: Ref, key: str = "k"):
    """Writes fields built from its parameters."""


def listed(s, title: str) -> list[str]:
    """The items under rubric ``title`` in ``s``'s reST."""
    rst = step_rst(s)
    start = rst.index(f"   .. rubric:: {title}") + 2
    return [line.removeprefix("   - ") for line in rst[start : rst.index("", start)]]


def test_fields_are_listed_as_the_body_indexes_them_each_parameter_in_its_colour():
    assert listed(full, "Reads") == [
        "every field of ``other``",
        r":annchain-acc:`bag[`\ :annchain-read:`src`\ :annchain-acc:`]`",
        r":annchain-acc:`bag[`\ :annchain-acc:`[m, `\ :annchain-write:`out`\ :annchain-write-index:`[0]`\ "
        r":annchain-acc:`]`\ :annchain-acc:`]`",
        r":annchain-acc:`other[`\ :annchain-read:`src`\ :annchain-acc:`]`",
    ]
    assert listed(full, "Makes") == [
        r":annchain-output:`fitted` (``Bag``) holding :annchain-acc:`fitted[`\ :annchain-read:`src`\ :annchain-acc:`]`",
        ":annchain-output:`later` (``Bag``), its fields known once the step runs",
        ":annchain-output:`kept` (``Bag``) with the fields it reads of ``other``, except those :annchain-read:`drop` names",
    ]


def test_a_template_is_written_in_its_types_notation():
    assert listed(accessors, "Writes") == [
        r":annchain-acc:`box[`\ :annchain-write:`out`\ :annchain-acc:`]`",
        r":annchain-acc:`box[`\ :annchain-acc:`B.m[`\ :annchain-write:`out`\ :annchain-write-index:`[1]`\ "
        r":annchain-acc:`]`\ :annchain-acc:`]`",
        r":annchain-acc:`box[`\ :annchain-acc:`B.u[f'{`\ :annchain-read:`use`\ :annchain-read-index:`[1]`\ "
        r":annchain-acc:`}`\ :annchain-acc:`_{`\ :annchain-param:`key`\ :annchain-acc:`}`\ :annchain-acc:`']`\ "
        r":annchain-acc:`]`",
    ]


def test_a_step_lists_only_what_it_declares():
    assert not any(line.startswith("   .. rubric:: Writes") for line in step_rst(load))


def code(s, language: str) -> list[str]:
    """The lines of ``s``'s first ``language`` code block, unindented."""
    rst = step_rst(s)
    start = next(i for i, line in enumerate(rst) if line.strip() == f".. code-block:: {language}") + 1
    start = next(i for i in range(start, len(rst)) if rst[i] == "") + 1
    end = next((i for i in range(start, len(rst)) if rst[i] == ""), len(rst))
    return [line.removeprefix("      ") for line in rst[start:end]]


def test_a_signature_has_the_annotations_and_defaults_one_parameter_a_line_when_long():
    assert code(full, "python") == [
        "full(",
        "    bag: Bag,",
        "    other: Bag,",
        "    opaque: int,",
        "    *,",
        "    src: tuple,",
        "    out: tuple,",
        "    drop: list[tuple],",
        "    target: OutputPath | None = None,",
        ")",
    ]
    assert code(documented, "python") == [
        "documented(bag: Bag, *, src: tuple, flavor: Literal['a', 'b'] = 'a', sep: str = '')"
    ]


def test_plan_steps_show_how_a_plan_gives_a_step_and_other_examples_stay_in_its_docstring():
    assert code(frames.ratio, "yaml") == [
        "- step: example:ratio",
        "  inputs: {frame: frame}",
        "  num: [hits]",
        "  den: [total]",
        "  out: [ratio]",
    ]
    assert not any("Examples" in line for line in step_rst(frames.ratio))
    assert any(">>> documented(" in line for line in step_rst(documented))


def test_a_step_without_plan_examples_shows_its_inputs_and_required_parameters_to_fill_in():
    assert code(full, "yaml") == [
        "- step: tests:contract",
        "  inputs: {bag: <bag>, other: <other>, opaque: <opaque>}",
        "  src: <src>",
        "  out: <out>",
        "  drop: <drop>",
    ]


def build(tmp_path, index: str) -> tuple[int, str]:
    (tmp_path / "conf.py").write_text('extensions = ["sphinx.ext.napoleon", "annchain_core.sphinxext"]\n')
    (tmp_path / "index.rst").write_text(f"T\n=\n\n{index}\n")
    code = build_main(["-q", "-W", "-b", "html", str(tmp_path), str(tmp_path / "out")])
    return code, (tmp_path / "out" / "index.html").read_text() if code == 0 else ""


def test_the_directive_builds_one_step_or_a_pattern_and_the_role_links(tmp_path):
    steps = "".join(f".. autostep:: {n}\n\n" for n in ("tests:contract", "tests:docs", "tests:accessors", "example:*"))
    code, html = build(tmp_path, f"{steps}See :annchain-step:`tests:docs`.")
    assert code == 0
    assert "annchain-read" in html and "example:write_frame" in html and "annchain-steps.css" in html
    assert 'href="#annchain-step-tests-docs"' in html


def test_an_unknown_step_fails_the_build(tmp_path):
    assert build(tmp_path, ".. autostep:: tests:missing")[0] != 0
