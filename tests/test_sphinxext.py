import inspect

from toy import Bag, load, save

from annchain import OutputPath, step
from annchain.fields import Field, SameFieldsAs
from annchain.sphinxext import contract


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


def test_a_contract_states_every_declaration():
    assert contract(full) == [
        "",
        ".. rubric:: Contract",
        "",
        ":Step: ``tests:contract``",
        ":Reads: ``bag``: ``src``, ``[m, {out[0]}]``; ``other``: whole, holding ``src``; ``opaque``: whole",
        ":Writes: ``bag``: ``out``, ``[layers, null]``",
        ":New outputs: ``fitted``: ``Bag`` with exactly ``src``; ``later``: ``Bag``, its fields known once the step "
        "runs; ``kept``: of ``other``'s type, the fields it reads of ``other``, except those ``drop`` names",
        ":Targets: ``target``",
        "",
    ]


def test_a_contract_leaves_out_what_a_step_does_not_declare():
    assert ":Writes:" not in "".join(contract(load)) and ":New outputs: ``bag``: ``Bag`` with" in "".join(
        contract(load)
    )
    assert contract(save)[-2] == ":Targets: ``target``"


def test_a_step_is_a_routine_so_sphinx_documents_it_as_a_function():
    assert inspect.isroutine(full)
    assert list(inspect.signature(full).parameters) == ["bag", "other", "opaque", "src", "out", "drop", "target"]
