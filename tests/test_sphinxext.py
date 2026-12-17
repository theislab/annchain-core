from typing import Literal

import frames
from sphinx.cmd.build import build_main
from toy import Bag, load, save

from annchain import OutputPath, step
from annchain.fields import SameFieldsAs
from annchain.sphinxext import step_rst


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


def test_a_contract_states_every_declaration_in_its_colour():
    assert [line for line in step_rst(full) if line.startswith("   - ")] == [
        "   - ``bag`` reads :annchain-read:`src` :annchain-read:`[m, {out[0]}]`; writes "
        ":annchain-write:`out` :annchain-write:`[layers, null]`",
        "   - ``other`` reads it whole, holding :annchain-read:`src`",
        "   - ``opaque`` reads it whole",
        "   - makes :annchain-output:`fitted: Bag` holding :annchain-output:`src`",
        "   - makes :annchain-output:`later: Bag` its fields known once the step runs",
        "   - makes :annchain-output:`kept: Bag` with the fields it reads of ``other``, except those ``drop`` names",
        "   - writes the path :annchain-target:`target`",
    ]


def test_a_contract_leaves_out_what_a_step_does_not_declare():
    assert not any("writes" in line for line in step_rst(load))
    assert "   - writes the path :annchain-target:`target`" in step_rst(save)


def test_a_signature_has_the_annotations_and_defaults_and_no_return_type():
    assert (
        "      full(bag: Bag, other: Bag, opaque: int, *, src: tuple, out: tuple, drop: list[tuple], "
        "target: OutputPath | None = None)"
    ) in step_rst(full)
    assert "      documented(bag: Bag, *, src: tuple, flavor: Literal['a', 'b'] = 'a', sep: str = '')" in step_rst(
        documented
    )


def test_plan_steps_show_how_a_plan_gives_a_step_and_other_examples_stay_in_its_docstring():
    rst = step_rst(frames.add_ratio)
    assert '      - {step: "example:add_ratio", inputs: {frame: frame}, num: [hits], den: [total], out: [ratio]}' in rst
    assert not any("Examples" in line for line in rst)
    assert any(">>> documented(" in line for line in step_rst(documented))


def test_a_step_without_plan_examples_shows_its_required_parameters():
    line = (
        '      - {step: "tests:contract", inputs: {bag: ..., other: ..., opaque: ...}, src: ..., out: ..., drop: ...}'
    )
    assert line in step_rst(full)
    assert '      - {step: "tests:docs", inputs: {bag: ...}, src: ...}' in step_rst(documented)


def build(tmp_path, index: str) -> tuple[int, str]:
    (tmp_path / "conf.py").write_text('extensions = ["sphinx.ext.napoleon", "annchain.sphinxext"]\n')
    (tmp_path / "index.rst").write_text(f"T\n=\n\n{index}\n")
    code = build_main(["-q", "-W", "-b", "html", str(tmp_path), str(tmp_path / "out")])
    return code, (tmp_path / "out" / "index.html").read_text() if code == 0 else ""


def test_the_directive_builds_one_step_or_a_pattern_and_the_role_links(tmp_path):
    code, html = build(tmp_path, ".. autostep:: tests:*\n\n.. autostep:: example:*\n\nSee :annchain-step:`tests:docs`.")
    assert code == 0
    assert "annchain-read" in html and "example:write_frame" in html and "annchain-steps.css" in html
    assert 'href="#annchain-step-tests-docs"' in html


def test_an_unknown_step_fails_the_build(tmp_path):
    assert build(tmp_path, ".. autostep:: tests:missing")[0] != 0
