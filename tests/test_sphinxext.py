import inspect

from toy import Bag, load, save

from annchain import OutputPath, step
from annchain.fields import Field, SameFieldsAs
from annchain.sphinxext import contract, setup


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
    lines = contract(load)
    assert not any(line.startswith(":Writes:") for line in lines)
    assert any(line.startswith(":New outputs: ``bag``: ``Bag`` with") for line in lines)
    assert ":Targets: ``target``" in contract(save)


def test_setup_connects_a_hook_that_adds_the_contract_to_steps_only():
    hooks = {}

    class App:
        def setup_extension(self, name):
            pass

        def connect(self, event, fn):
            hooks[event] = fn

    setup(App())
    add = hooks["autodoc-process-docstring"]
    add(None, "function", "full", full, None, lines := ["Its docstring."])
    assert lines == ["Its docstring.", *contract(full)]
    add(None, "function", "len", len, None, lines := ["len"])
    assert lines == ["len"]


def test_a_step_is_a_routine_so_autodoc_documents_it_as_a_function():
    assert inspect.isroutine(full)
