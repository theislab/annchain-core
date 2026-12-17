import frames
import pytest
from toy import Bag, load, save

from annchain import OutputPath, step
from annchain.fields import Field, SameFieldsAs
from annchain.sphinxext import contract, signature, split_sections, step_rst


@step(
    "tests:contract",
    reads={"bag": ["src", ["m", "{out[0]}"]], "other": ["src"]},
    writes={"bag": ["out", ["layers", None]]},
    outputs={"fitted": (Bag, ["src"]), "later": Bag, "kept": SameFieldsAs("other", drop="drop")},
    reads_all=("other",),
)
def full(
    bag: Bag, other: Bag, opaque: int, *, src: Field, out: Field, drop: list[Field], target: OutputPath | None = None
):
    """Declares one of everything."""


def test_a_contract_states_every_declaration_with_its_type_in_its_colour():
    assert contract(full) == [
        "- ``bag: Bag`` reads :annchain-read:`src: Field` :annchain-read:`[m, {out[0]}]`; writes "
        ":annchain-write:`out: Field` :annchain-write:`[layers, null]`",
        "- ``other: Bag`` reads it whole, holding :annchain-read:`src: Field`",
        "- ``opaque: int`` reads it whole",
        "- makes :annchain-output:`fitted: Bag` holding :annchain-output:`src: Field`",
        "- makes :annchain-output:`later: Bag` its fields known once the step runs",
        "- makes :annchain-output:`kept: Bag` with the fields it reads of ``other``, except those ``drop`` names",
        "- writes the path :annchain-target:`target: OutputPath | None`",
    ]


def test_a_contract_leaves_out_what_a_step_does_not_declare():
    assert not any("writes" in line for line in contract(load))
    assert "- writes the path :annchain-target:`target: OutputPath`" in contract(save)


def test_a_signature_has_the_annotations_and_no_return_type():
    assert signature(full) == (
        "full(bag: Bag, other: Bag, opaque: int, *, src: Field, out: Field, drop: list[Field], "
        "target: OutputPath | None = None)"
    )


def test_parameters_and_examples_are_split_from_the_docstring():
    rest, params, examples = split_sections(frames.add_ratio.fn.__doc__)
    assert params == {"num": "The numerator column.", "den": "The denominator column.", "out": "The column to add."}
    assert examples == [
        '- {step: "example:add_ratio", inputs: {frame: frame}, num: [hits], den: [total], out: [ratio]}'
    ]
    assert "Parameters" not in rest and "Examples" not in rest and "Notes" in rest


def test_a_step_is_documented_as_a_plan_uses_it():
    rst = step_rst(frames.add_ratio)
    assert rst[0] == ".. annchain-step:: example:add_ratio"
    assert '      - {step: "example:add_ratio", inputs: {frame: frame}, num: [hits], den: [total], out: [ratio]}' in rst
    assert (
        '      - {step: "tests:contract", inputs: {bag: ..., other: ..., opaque: ...}, src: ..., out: ..., drop: ...}'
        in (step_rst(full))
    )  # no Examples: a line with its required parameters
    linked = "      add_ratio(frame: DataFrame, \\*, num: :doc:`Field <fields>`, den: :doc:`Field <fields>`, out: :doc:`Field <fields>`)"
    assert linked in step_rst(frames.add_ratio, fields_doc="fields")
    assert "      * - :annchain-write:`out`" in rst and "        - The column to add." in rst
    assert "        - Description" in rst
    assert "        - Description" not in step_rst(full)  # no Parameters section, no empty column


def test_the_directives_build(tmp_path):
    sphinx = pytest.importorskip("sphinx.cmd.build")
    (tmp_path / "conf.py").write_text('extensions = ["annchain.sphinxext"]\n')
    (tmp_path / "index.rst").write_text("T\n=\n\n.. autostep:: tests:contract\n\n.. autosteps:: example:\n")
    assert sphinx.build_main(["-q", "-W", "-b", "html", str(tmp_path), str(tmp_path / "out")]) == 0
    html = (tmp_path / "out" / "index.html").read_text()
    assert "annchain-read" in html and "example:write_frame" in html and "annchain-steps.css" in html
