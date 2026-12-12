import json
import os
import re
import shutil
import subprocess
import sys
import weakref
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import scipy.sparse as sp
import toy
from toy import Bag, expect

from annchain import (
    Chain,
    InputPaths,
    OutputPath,
    Plan,
    PlanError,
    PlanStep,
    register_type,
    step,
)
from annchain._cli import main
from annchain.fields import ALL_FIELDS, Field, same_fields_as


def load_step(source="raw", **params):
    return {"step": "tests:load", "inputs": {"source": source}, **params}


def double_step(src, out, obj="bag"):
    return {"step": "tests:double", "inputs": {"bag": obj}, "src": src, "out": out}


def save_step(target, fields, obj="bag"):
    return {"step": "tests:save", "inputs": {"bag": obj}, "target": str(target), "fields": fields}


def read(path):
    return json.loads(path.read_text())


def test_load_steps_and_save_a_target(stored, tmp_path):
    returned = Plan(
        {"raw": InputPaths(stored)},
        [load_step(fields=[["a"]]), double_step(["a"], ["b"]), save_step(out := tmp_path / "out.json", [["b"]])],
    ).run()
    assert read(out) == {"b": [2.0, 4.0, 6.0]}
    assert returned == {}  # the save makes no new object


def test_every_problem_is_found_before_anything_runs(stored, tmp_path):
    (taken := tmp_path / "taken.json").write_text("{}")
    plan = Plan(
        {"raw": InputPaths(stored), "gone": InputPaths(tmp_path / "gone.json")},
        [
            load_step(fields=[["a"], ["zz"]]),
            double_step(["q"], ["a"]),
            {"step": "tests:double", "inputs": {"bag": "raw"}, "src": ["a"], "out": ["b"]},
            save_step(taken, [["a"]]),
            save_step(tmp_path / "twice.json", [["a"]]),
            save_step(tmp_path / "twice.json", [["a"]]),
            {"step": "tests:nope", "inputs": {}},
        ],
    )
    with pytest.raises(PlanError) as e:
        plan.check()
    lines = str(e.value).splitlines()
    assert lines[0].startswith("input 'gone':")
    assert "reads ['[zz]'] of 'raw', which no input or earlier step provides" in lines[1]
    assert "reads ['[q]'] of 'bag', which no input or earlier step provides" in lines[2]
    assert "would overwrite ['[a]'] of 'bag'" in lines[3]
    assert "'raw' is of type InputPaths; the step takes tests:bag; read it with a load step" in lines[4]
    assert "taken.json exists; targets are written once" in lines[5]
    assert "twice.json is written twice" in lines[6]
    assert "no step 'tests:nope'" in lines[7]
    assert len(lines) == 8
    assert not (tmp_path / "twice.json").exists()


@step(
    "tests:wants_csr", reads={"bag": [["a"]]}, check=lambda params, inputs: expect(inputs, "bag", "annchain:scipy-csr")
)
def wants_csr(bag: Bag):
    """Reads ``a`` as CSR."""


def test_a_check_may_give_the_forms_it_is_given(bag):
    as_given = lambda p, inputs: {"copy": {f: forms for f, forms in inputs["bag"].items() if forms is not None}}

    @step("tests:copy_a", reads={"bag": [["a"]]}, outputs={"copy": same_fields_as("bag")}, check=as_given)
    def copy_a(bag: Bag):
        return Bag({("a",): sp.csr_matrix(bag["a",])})

    copy, read = {"step": copy_a, "inputs": {"bag": "bag"}}, {"step": wants_csr, "inputs": {"bag": "copy"}}
    with pytest.raises(
        PlanError, match=r"step 2 \(tests:wants_csr\): bag\[a\] is annchain:numpy, expected annchain:sci"
    ):
        Plan({"bag": bag}, [copy, read]).check()
    with pytest.raises(TypeError, match=r"copy\[a\] is annchain:scipy-csr, expected \('annchain:numpy',\)"):
        copy_a(bag)  # given numpy, it makes a csr


@step("tests:fail", reads={"bag": [["a"]]})
def fail(bag: Bag):
    raise RuntimeError("boom")


def test_a_target_left_by_a_failed_run_is_refused(stored, tmp_path):
    plan = Plan(
        {"raw": InputPaths(stored)},
        [load_step(), save_step(tmp_path / "new" / "early.json", [["a"]]), {"step": fail, "inputs": {"bag": "bag"}}],
    )
    with pytest.raises(RuntimeError, match="boom"):
        plan.run()
    with pytest.raises(PlanError, match="early.json exists; targets are written once"):
        plan.run()


@step("tests:squat")
def squat(*, path: str):
    """Writes ``path`` without declaring it a target."""
    Path(path).write_text("theirs")


def test_a_target_made_after_the_check_is_not_overwritten(stored, tmp_path):
    target = tmp_path / "o.json"
    plan = Plan(
        {"raw": InputPaths(stored)}, [load_step(), {"step": squat, "path": str(target)}, save_step(target, [["a"]])]
    )
    with pytest.raises(FileExistsError, match="o.json exists"):
        plan.run()
    assert target.read_text() == "theirs"


def test_an_overwrite_target_is_replaced_when_its_step_runs(stored, tmp_path):
    (target := tmp_path / "o.json").write_text("old")
    save = {"step": "tests:save", "inputs": {"bag": "bag"}, "target": {"path": str(target), "overwrite": True}}
    failing = {"step": "tests:fail", "inputs": {"bag": "bag"}}
    with pytest.raises(RuntimeError, match="boom"):
        Plan({"raw": InputPaths(stored)}, [load_step(), failing, {**save, "fields": [["a"]]}]).run()
    assert target.read_text() == "old"  # removed only just before its step
    plan = Plan({"raw": InputPaths(stored)}, [load_step(), {**save, "fields": [["a"]]}])
    plan.to_yaml(f := tmp_path / "plan.yml")
    Plan.load(f).run()
    assert read(target) == {"a": [1.0, 2.0, 3.0]}


@step("tests:write_dirs")
def write_dirs(*, target: OutputPath, other: OutputPath | None = None):
    """A folder at ``target``, and at ``other`` if given."""
    for t in (target, other):
        if t is not None:
            t.path.mkdir()
            (t.path / "new").write_text("1")


def test_an_overwrite_folder_is_replaced_whole(tmp_path):
    (target := tmp_path / "d").mkdir()
    (target / "old").write_text("1")
    Plan({}, [{"step": write_dirs, "target": {"path": str(target), "overwrite": True}}]).run()
    assert [p.name for p in target.iterdir()] == ["new"]


def test_an_overwrite_target_stays_when_another_target_of_its_step_is_taken(tmp_path):
    (a := tmp_path / "a").mkdir()
    b = tmp_path / "b"
    plan = Plan(
        {},
        [
            {"step": squat, "path": str(b)},
            {"step": write_dirs, "target": {"path": str(a), "overwrite": True}, "other": str(b)},
        ],
    )
    with pytest.raises(FileExistsError, match="b exists"):
        plan.run()
    assert a.is_dir()


def test_an_overwrite_target_may_not_hold_an_input(stored, tmp_path):
    plan = Plan(
        {"raw": InputPaths(stored)}, [{"step": write_dirs, "target": {"path": str(tmp_path), "overwrite": True}}]
    )
    with pytest.raises(PlanError, match="holds input 'raw'"):
        plan.check()


@pytest.mark.parametrize(
    ("target", "match"),
    [
        ({"overwrite": True}, "a target is a path or"),
        ({"path": "o", "overwrite": True, "mode": "w"}, "a target is a path or"),
        ({"path": "o", "overwrite": "yes"}, "true or false"),
    ],
)
def test_a_target_mapping_is_a_path_and_overwrite(target, match, tmp_path):
    with pytest.raises(PlanError, match=match):
        Plan({}, [{"step": write_dirs, "target": target}], folder=tmp_path).check()


def test_a_target_the_step_did_not_write_fails(bag, tmp_path):
    @step("tests:lazy_writer")
    def lazy_writer(bag: Bag, *, target: OutputPath): ...

    with pytest.raises(ValueError, match="nothing was written"):
        lazy_writer(bag, target=tmp_path / "x.json")


def test_yaml_round_trip_keeps_relative_paths(stored, tmp_path):
    plan = Plan({"raw": InputPaths(stored)}, [load_step(fields=[["a"]]), save_step(tmp_path / "o.json", [["a"]])])
    plan.to_yaml(f := tmp_path / "plan.yml")
    text = f.read_text()
    assert "in.json" in text and str(tmp_path) not in text
    Plan.load(f).run()
    assert read(tmp_path / "o.json") == {"a": [1.0, 2.0, 3.0]}


def test_a_relative_target_stays_relative_to_the_plan_folder(stored, tmp_path, monkeypatch):
    (elsewhere := tmp_path / "elsewhere").mkdir()
    (tmp_path / "sub").mkdir()
    monkeypatch.chdir(elsewhere)
    plan = Plan({"raw": InputPaths(stored)}, [load_step(fields=[["a"]]), save_step("o.json", [["a"]])], folder=tmp_path)
    plan.to_yaml(f := tmp_path / "sub" / "plan.yml")
    Plan.load(f).run()
    assert read(tmp_path / "o.json") == {"a": [1.0, 2.0, 3.0]}


def chain(stored, tmp_path):
    return Chain(
        {
            "prep": {
                "inputs": {"raw": str(stored)},
                "steps": [load_step(), double_step(["a"], ["b"]), save_step(tmp_path / "b.json", [["b"]])],
            },
            "use": {
                "inputs": {"raw": [str(stored), str(tmp_path / "b.json")]},
                "steps": [
                    load_step(fields=[["a"], ["b"]]),
                    double_step(["b"], ["c"]),
                    save_step(tmp_path / "c.json", [["c"]]),
                ],
            },
        }
    )


def test_a_chain_links_plans_by_paths(stored, tmp_path):
    c = chain(stored, tmp_path)
    shown = c.check()
    assert [d["step"] for d in shown["use"]] == ["tests:load", "tests:double", "tests:save"]
    assert shown["use"][1]["reads"] == {"bag": [["b"]]} and c.check(only="prep") == {"prep": c.plans["prep"].check()}
    with pytest.raises(PlanError, match="b.json'] do not exist"):
        c.check(only="use")
    assert c.run() == ["prep", "use"]
    assert read(tmp_path / "c.json") == {"c": [4.0, 8.0, 12.0]}


def test_a_later_plan_reads_only_what_an_earlier_one_writes(stored, tmp_path):
    c = chain(stored, tmp_path)
    c.plans["use"].steps[1] = PlanStep.from_dict(double_step(["zz"], ["c"]))
    with pytest.raises(PlanError, match=r"plan 'use': step 2 .*reads \['\[zz\]'\]"):
        c.check()


def test_a_same_as_output_has_the_forms_its_check_gives(bag):
    reader = {"step": wants_csr, "inputs": {"bag": "copy"}}
    Plan({"bag": bag}, [{"step": copy_read, "inputs": {"bag": "bag"}}, reader]).check()  # a copy may be in any form
    with pytest.raises(PlanError, match="expected"):
        Plan({"copy": bag}, [reader]).check()


def test_a_step_taking_the_whole_value_keeps_what_earlier_steps_added(bag):
    @step("tests:whole")
    def whole(d: dict): ...

    Plan(
        {"bag": bag}, [double_step(["a"], ["b"]), {"step": whole, "inputs": {"d": "bag"}}, double_step(["b"], ["c"])]
    ).check()


@step("tests:either", outputs={"x": Bag | int})
def either(bag: Bag, *, empty_bag: bool = False):
    """3, or an empty bag."""
    return Bag() if empty_bag else 3


@step("tests:takes_int", outputs={"got": int})
def takes_int(n: int):
    """``n`` back."""
    return n


def either_then_int(empty_bag=False):
    return [
        {"step": either, "inputs": {"bag": "bag"}, "empty_bag": empty_bag},
        {"step": takes_int, "inputs": {"n": "x"}},
    ]


def test_an_output_of_several_classes_feeds_a_step_taking_one(bag):
    assert Plan({"bag": bag}, either_then_int()).run() == {"got": 3}


def test_cli_target_keeps_overwrite(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    Plan({}, [{"step": write_dirs, "target": {"path": "w", "overwrite": True}}], folder=tmp_path).to_yaml(
        g := tmp_path / "w.yml"
    )
    (tmp_path / "moved").mkdir()
    main(["chain", "-f", str(g), "--target", "w=moved"])
    assert [p.name for p in (tmp_path / "moved").iterdir()] == ["new"]


def test_check_shows_an_overwrite_target(tmp_path):
    target = {"path": str(tmp_path / "d"), "overwrite": True}
    assert Plan({}, [{"step": write_dirs, "target": target}]).check()[0]["params"]["target"] == target


def test_cli_runs_one_plan_with_staged_paths(stored, tmp_path, monkeypatch, capsys):
    chain(stored, tmp_path).to_yaml(f := tmp_path / "chain.yml")
    monkeypatch.chdir(tmp_path)
    main(["check", str(f)])
    main(["list"])
    main(["bind", "tests:double", "--set", "src=[a]", "--set", "out=[b]"])
    shown = capsys.readouterr().out
    assert '"plan": "prep", "step": "tests:load"' in shown  # check: what each step reads and writes
    assert "\ntests:double\n" in shown and '"step": "tests:double"' in shown  # list, then bind
    main(["chain", "-f", str(f), "--plan", "prep", "--target", "b.json=staged.json"])
    assert read(tmp_path / "staged.json") == {"b": [2.0, 4.0, 6.0]}
    main(["chain", "-f", str(f), "--plan", "use", "--input", f"raw=[{stored}, staged.json]"])
    assert read(tmp_path / "c.json") == {"c": [4.0, 8.0, 12.0]}
    main(
        [
            "chain",
            "--input",
            f"raw={stored}",
            "then",
            "tests:load",
            "source=raw",
            "then",
            "tests:save",
            "bag=bag",
            "target=inline.json",
            "fields=[[a]]",
        ]
    )
    assert read(tmp_path / "inline.json") == {"a": [1.0, 2.0, 3.0]}


def test_a_plugin_from_an_entry_point_in_its_own_process(stored, tmp_path):
    plugin = tmp_path / "plugin"
    (info := plugin / "ext-1.0.dist-info").mkdir(parents=True)
    (info / "METADATA").write_text("Name: ext\nVersion: 1.0\n")
    (info / "entry_points.txt").write_text(
        "[annchain.steps]\next = ext_steps\ntests = toy\n"  # one entry point per package, not per step
    )
    (plugin / "ext_steps.py").write_text("""\
import numpy as np
from annchain import step
from toy import Bag

@step("ext:sum", reads={"bag": [["a"]]}, writes={"bag": [["s"]]})
def total(bag: Bag):
    "The sum of a."
    bag["s",] = np.asarray([bag["a",].sum()])
""")
    steps = [load_step(), {"step": "ext:sum", "inputs": {"bag": "bag"}}, save_step("s.json", [["s"]])]
    (f := tmp_path / "chain.yml").write_text(json.dumps({"inputs": {"raw": "in.json"}, "steps": steps}))
    tests = os.path.dirname(__file__)
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(plugin), tests, *sys.path])}
    run = subprocess.run(
        [shutil.which("annchain", path=os.path.dirname(sys.executable)), "chain", "-f", str(f)],  # the command
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert run.returncode == 0, run.stderr
    assert read(tmp_path / "s.json") == {"s": [6.0]}


def test_a_path_reference_made_by_hand_takes_strings(stored):
    assert set(toy.load(InputPaths(str(stored)))) == {("a",), ("m", "x")}


def test_a_target_may_be_given_as_a_target(bag, tmp_path):
    toy.save(bag, target=OutputPath(tmp_path / "o.json"), fields=[["a"]])
    assert read(tmp_path / "o.json") == {"a": [0.0, 1.0, 2.0]}


def test_an_optional_output_path_is_written_when_given(bag, tmp_path):
    @step("tests:maybe_save", reads={"bag": ["fields"]})
    def maybe_save(bag: Bag, *, fields: list[Field] | None = None, report: OutputPath | None = None):
        if report is not None:
            with report.path.open("x") as f:
                json.dump(sorted("/".join(k) for k in bag), f)

    maybe_save(bag, fields=[["a"]], report=tmp_path / "r.json")
    assert read(tmp_path / "r.json") == ["a"]
    maybe_save(bag)  # neither given: reads the whole bag, writes nothing


@step("tests:shout", outputs={"loud": str})
def shout(word: str):
    """``word`` in capitals."""
    return word.upper()


def test_a_string_in_python_is_a_value(stored):
    assert shout("world") == "WORLD"
    assert Plan({"w": "world"}, [{"step": shout, "inputs": {"word": "w"}}]).run()["loud"] == "WORLD"


@step("tests:take_whole", outputs={"n": int}, check=lambda params, inputs: expect(inputs, "thing", "annchain:numpy"))
def take_whole(thing: object):
    """1, for a numpy array."""
    return 1


@step("tests:load_unseen", outputs={"bag": (Bag, [ALL_FIELDS])})
def load_unseen(source: InputPaths):
    """A bag from a JSON file; its fields are known only once it is read."""
    return toy.load.fn(source, fields=[ALL_FIELDS])


def test_what_the_planner_cannot_see_is_checked_when_the_step_runs(stored):
    plan = Plan(
        {"raw": InputPaths(stored)}, [{"step": load_unseen, "inputs": {"source": "raw"}}, double_step(["zz"], ["b"])]
    )
    plan.check()
    with pytest.raises(ValueError, match=r"reads \['\[zz\]'\] of 'bag'"):
        plan.run()


def load_checked(check):
    """``tests:load`` again, with ``check``."""
    return step(
        "tests:load_checked",
        reads={"source": ["fields"]},
        outputs={"bag": (Bag, same_fields_as("source"))},
        check=check,
    )(toy.load.fn)


def test_a_load_is_told_how_its_files_hold_each_field_not_their_forms(stored):
    told = []
    load = load_checked(lambda p, inputs: told.append(inputs["source"]))
    Plan({"raw": InputPaths(stored)}, [{"step": load, "inputs": {"source": "raw"}}]).run()
    assert told == [{("a",): [1.0, 2.0, 3.0], ("m", "x"): [1.0, 1.0, 1.0]}] * 2  # the planner's, then the run's


def test_a_check_is_given_no_fields_while_its_input_fields_are_unknown(stored, tmp_path):
    load = load_checked(lambda p, inputs: {"bag": {(f[0],): "annchain:numpy" for f in inputs["source"]}})
    first = Plan(
        {"raw": InputPaths(stored)},
        [{"step": load_unseen, "inputs": {"source": "raw"}}, save_step(out := tmp_path / "out.json", [ALL_FIELDS])],
    )
    later = Plan({"saved": InputPaths(out)}, [{"step": load, "inputs": {"source": "saved"}}])
    Chain({"first": first, "later": later}).check()  # the fields of out.json are known once first has run


def test_relative_paths_are_taken_from_where_the_plan_is_made(stored, tmp_path, monkeypatch):
    monkeypatch.chdir(stored.parent)
    plan = Plan({"raw": InputPaths("in.json")}, [load_step(), save_step("o.json", [["a"]])])
    (other := tmp_path / "other").mkdir()
    monkeypatch.chdir(other)
    plan.run()
    assert read(stored.parent / "o.json") == {"a": [1.0, 2.0, 3.0]}


@step("tests:copy_read", reads={"bag": [["a"]]}, outputs={"copy": same_fields_as("bag")})
def copy_read(bag: Bag):
    """A new bag of the fields read: ``a``."""
    return Bag(bag)


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (["chain"], r"^give a chain file \(-f\) or inline steps after 'then'$"),
        (["chain", "--plan", "p", "then", "tests:load"], r"--plan and --target choose in a chain file"),
        (["chain", "--target", "a=b", "then", "tests:load"], r"--plan and --target choose in a chain file"),
        (["bind", "nosuch:step"], r"no step 'nosuch:step'"),
        (["bind", "tests:double", "--set", "src=[a]"], r"needs the parameters \['out'\]"),
        (["bind", "tests:double", "--set", "src"], r"--set takes KEY=VALUE, got 'src'"),
        (["chain", "then", "then", "tests:load"], r"an empty step between 'then's"),
        (["chain", "-f", "{chain}", "then", "tests:load"], r"give a chain file \(-f\) or inline steps .*, not both"),
        (["chain", "-f", "{chain}", "--input", "raw=x"], r"--input and --target replace one plan's"),
        (["chain", "-f", "{chain}", "--plan", "nope"], r"no plan 'nope'"),
        (["chain", "-f", "{chain}", "--plan", "prep", "--input", "zz=x"], r"plan 'prep' has no inputs \['zz'\]"),
        (
            ["chain", "-f", "{chain}", "--plan", "prep", "--input", "raw=3"],
            r"--input raw takes a path or a list of them",
        ),
        (
            ["chain", "-f", "{chain}", "--plan", "prep", "--input", "raw=[]"],
            r"--input raw takes a path or a list of them",
        ),
        (["chain", "-f", "{chain}", "--plan", "prep", "--target", "nope.json=x.json"], r"writes no target"),
        (["check", "{broken}"], r"the chain has problems:\n.*do not exist"),
    ],
)
def test_the_cli_says_what_is_wrong(argv, message, stored, tmp_path):
    files = {
        "chain": tmp_path / "chain.yml",
        "broken": write(tmp_path / "b.yml", "inputs: {raw: gone.json}\nsteps: []"),
    }
    chain(stored, tmp_path).to_yaml(files["chain"])
    with pytest.raises(SystemExit, match=message):
        main([a.format(**files) for a in argv])


def test_a_field_written_in_unknown_forms_is_checked_when_its_reader_runs(bag):
    @step("tests:unsaid", reads={"bag": [["a"]]}, writes={"bag": [["b"]]})  # no check: the forms of [b] are unknown
    def unsaid(bag: Bag):
        bag["b",] = bag["a",] * 2

    Plan({"bag": bag}, [{"step": unsaid, "inputs": {"bag": "bag"}}, double_step(["b"], ["c"])]).check()


def test_a_field_under_a_prefix_written_of_an_object_seen_only_when_read_may_be_read(stored, tmp_path):
    first = Plan(
        {"raw": InputPaths(stored)},
        [{"step": load_unseen, "inputs": {"source": "raw"}}, save_step(tmp_path / "m.json", [["m"]])],
    )
    later = Plan(
        {"m": InputPaths(tmp_path / "m.json")}, [load_step("m", fields=[["m", "x"]]), double_step(["m", "x"], ["c"])]
    )
    Chain({"first": first, "later": later}).check()  # what is under [m] is known once first has run
    with pytest.raises(PlanError, match=r"plan 'later': step 2 .*reads \['\[m, y\]'\]"):  # the load reads [m, x] only
        Chain({"first": first, "later": Plan(later.inputs, [*later.steps[:1], double_step(["m", "y"], ["c"])])}).check()


def test_a_target_holds_only_the_fields_written_even_of_an_object_seen_only_when_read(stored, tmp_path):
    first = Plan(
        {"raw": InputPaths(stored)},
        [{"step": load_unseen, "inputs": {"source": "raw"}}, save_step(tmp_path / "a.json", [["a"]])],
    )
    later = Plan({"a": InputPaths(tmp_path / "a.json")}, [load_step("a"), double_step(["m", "x"], ["c"])])
    with pytest.raises(PlanError, match=r"plan 'later': step 2 .*reads \['\[m, x\]'\]"):
        Chain({"first": first, "later": later}).check()


def test_a_load_of_an_existing_and_a_pending_path_sees_both(stored, tmp_path):
    first = Plan(
        {"raw": InputPaths(stored)},
        [load_step(), double_step(["a"], ["b"]), save_step(b := tmp_path / "b.json", [["b"]])],
    )
    both = {"both": InputPaths([stored, b])}
    Chain({"first": first, "later": Plan(both, [load_step("both", fields=[["m", "x"], ["b"]])])}).check()
    with pytest.raises(PlanError, match=r"plan 'later': step 1 .*reads \['\[c\]'\] of 'both'"):
        Chain({"first": first, "later": Plan(both, [load_step("both", fields=[["c"]])])}).check()


def test_a_hook_failing_with_any_error_is_reported_with_every_other_problem(bag, stored):
    def positive(p):
        assert p["n"] > 0, "n must be positive"

    class BrokenPaths(InputPaths):
        pass

    class BrokenFieldHandler(toy.BagPathsFieldHandler):
        def fields(self, paths):
            raise RuntimeError("cannot read the header")

    register_type(BrokenPaths, name="tests:broken-paths", handler=BrokenFieldHandler())

    @step("tests:checked", reads={"bag": [["a"]]}, validate_params=positive)
    def checked(bag: Bag, *, n: int): ...

    @step("tests:load_broken", reads={"source": ["fields"]}, outputs={"bag": (Bag, same_fields_as("source"))})
    def load_broken(source: BrokenPaths, *, fields: list[Field] = [ALL_FIELDS]):  # noqa: B006
        return Bag()

    steps = [
        {"step": checked, "inputs": {"bag": "bag"}, "n": -1},
        {"step": load_broken, "inputs": {"source": "raw"}, "outputs": {"bag": "loaded"}},
        {"step": checked, "inputs": {"bag": "nope"}, "n": 1},
    ]
    with pytest.raises(PlanError) as e:
        Plan({"bag": bag, "raw": InputPaths(stored)}, steps).check()
    assert re.findall(r"^step \d \(.*?\)", str(e.value), re.MULTILINE) == [
        "step 1 (tests:checked)",
        "step 2 (tests:load_broken)",
        "step 3 (tests:checked)",
    ]
    assert "n must be positive" in str(e.value) and "cannot read the header" in str(e.value)


def test_a_plan_file_refuses_code_defined_in_main(bag, tmp_path, monkeypatch):
    @step("tests:main_only", reads={"bag": [["a"]]})
    def main_only(bag: Bag): ...

    monkeypatch.setattr(main_only.fn, "__module__", "__main__")
    plan = Plan({"raw": InputPaths(tmp_path / "in.json")}, [{"step": main_only, "inputs": {"bag": "raw"}}])
    with pytest.raises(ValueError, match=r"step 'tests:main_only' is defined in __main__"):
        plan.to_yaml(tmp_path / "plan.yml")


def test_a_written_plan_names_every_parameter(stored, tmp_path):
    plan = Plan({"raw": InputPaths(stored)}, [load_step(), double_step(["a"], ["b"])])
    assert plan.to_dict()["steps"] == [
        {"step": "tests:load", "inputs": {"source": "raw"}, "fields": [[]]},
        {"step": "tests:double", "inputs": {"bag": "bag"}, "src": ["a"], "out": ["b"]},
    ]
    plain = Plan({"n": 3}, [{"step": options, "inputs": {"bag": "n"}, "rename": {"a": "b"}, "k": np.int64(2)}])
    written = plain.steps[0].to_dict()  # a mapping and a numpy number, as YAML holds them
    assert (written["rename"], written["k"], type(written["k"])) == ({"a": "b"}, 2, int)
    assert Plan.from_dict({"inputs": {"n": 3}, "steps": []}).inputs == {"n": 3}  # a value that is no path stays one


def test_a_plan_returns_what_its_last_step_makes_and_frees_each_object_after_its_last_reader():
    made = []

    @step("tests:make_bag", outputs={"bag": (Bag, [ALL_FIELDS])})
    def make_bag():
        made.append(weakref.ref(b := Bag({("a",): np.ones(2)})))
        return b

    @step("tests:alive", outputs={"n": int})
    def alive(copy: Bag):
        return sum(r() is not None for r in made)

    steps = [
        {"step": make_bag},
        {"step": copy_read, "inputs": {"bag": "bag"}},
        {"step": alive, "inputs": {"copy": "copy"}},
    ]
    assert Plan({}, steps).run() == {"n": 0}  # the last step's outputs; bag is gone once copied


@step("tests:pair")
def pair(a: Bag, b: Bag):
    """Takes two bags."""


@step("tests:two_out", outputs={"x": int, "y": int})
def two_out(bag: Bag):
    """Two numbers."""
    return {"x": 1, "y": 2}


@step("tests:count", outputs={"n": int})
def count(xs: list[int]):
    """How many."""
    return len(xs)


@step("tests:odd_default")
def odd_default(bag: Bag, *, how: object = object()):
    """A default no plan file can hold."""


@step("tests:options")
def options(bag: object, *, rename: dict | None = None, k: int = 0):
    """Takes a mapping and a number."""


def write(path, text):
    path.write_text(text)
    return path


REFUSED = {
    "a load's forms against a reader": (
        lambda e: Plan({"raw": InputPaths(e.stored)}, [load_step(), {"step": wants_csr, "inputs": {"bag": "bag"}}]),
        r"step 2 \(tests:wants_csr\): bag\[a\] is annchain:numpy, expected annchain:scipy-csr",
    ),
    "a fielded value taken whole": (
        lambda e: Plan({"b": e.bag}, [{"step": take_whole, "inputs": {"thing": "b"}}]),
        r"thing is Bag, expected annchain:numpy",
    ),
    "a copy has only the fields read": (
        lambda e: Plan(
            {"bag": e.bag}, [{"step": copy_read, "inputs": {"bag": "bag"}}, save_step("o", [["m", "x"]], "copy")]
        ),
        r"reads \['\[m, x\]'\] of 'copy'",
    ),
    "a target inside an input": (
        lambda e: Plan({"bag": e.bag, "store": InputPaths(e.tmp_path)}, [save_step(e.tmp_path / "new.json", [["a"]])]),
        r"is inside input 'store'",
    ),
    "nested targets": (
        lambda e: Plan(
            {"bag": e.bag}, [save_step(e.tmp_path / "out", [["a"]]), save_step(e.tmp_path / "out" / "x.json", [["a"]])]
        ),
        r"out/x.json and \S*out, also written, are nested",
    ),
    "an input the step does not have": (
        lambda e: Plan({"bag": e.bag}, [{**double_step(["a"], ["b"]), "inputs": {"bag": "bag", "other": "bag"}}]),
        r"has no inputs \['other'\]; its inputs are \['bag'\]",
    ),
    "an output the step does not have": (
        lambda e: Plan({"bag": e.bag}, [{"step": copy_read, "inputs": {"bag": "bag"}, "outputs": {"nope": "x"}}]),
        r"has no new outputs \['nope'\]; they are \['copy'\]",
    ),
    "one object for two inputs": (
        lambda e: Plan({"bag": e.bag}, [{"step": pair, "inputs": {"a": "bag", "b": "bag"}}]),
        "binds one object to two of its inputs",
    ),
    "two outputs under one name": (
        lambda e: Plan({"bag": e.bag}, [{"step": two_out, "inputs": {"bag": "bag"}, "outputs": {"x": "n", "y": "n"}}]),
        "binds two outputs to one object",
    ),
    "a new output named like an object": (
        lambda e: Plan({"bag": e.bag, "copy": e.bag}, [{"step": copy_read, "inputs": {"bag": "bag"}}]),
        r"new objects \['copy'\] would reuse names in use",
    ),
    "an unbound input": (
        lambda e: Plan({"bag": e.bag}, [{**double_step(["a"], ["b"]), "inputs": {}}]),
        r"input 'bag' is not bound to an object",
    ),
    "a value of another generic": (
        lambda e: Plan({"xs": "s"}, [{"step": count, "inputs": {"xs": "xs"}}]),
        r"'xs' is of type str; the step takes list",
    ),
    "a read no input or earlier step provides": (
        lambda e: Plan({"bag": e.bag}, [double_step(["zz"], ["b"])]),
        r"step 1 \(tests:double\): reads \['\[zz\]'\] of 'bag', which no input or earlier step provides",
    ),
    "an unknown plan": (lambda e: Chain({}), r"no plan 'x'", {"only": "x"}),
}


@pytest.fixture
def e(bag, stored, tmp_path):
    return SimpleNamespace(bag=bag, stored=stored, tmp_path=tmp_path)


@pytest.mark.parametrize(("make", "message", "kw"), [(*v, {})[:3] for v in REFUSED.values()], ids=list(REFUSED))
def test_the_planner_refuses(e, make, message, kw):
    with pytest.raises(PlanError, match=message):
        make(e).check(**kw)


FAILS = {
    "a path given as a string": (
        lambda e: toy.load(str(e.stored)),
        PlanError,
        r"is of type str; the step takes tests:bag-paths; give a path as InputPaths",
    ),
    "a value of the wrong class at run time": (
        lambda e: Plan({"bag": e.bag}, either_then_int(empty_bag=True)).run(),
        TypeError,
        r"input 'n' takes int, got Bag",
    ),
    "a plan dict with other keys": (
        lambda e: Plan.from_dict({"inputs": {}, "steps": [], "extra": 1}),
        ValueError,
        r"a plan has inputs and steps, not \['extra'\]",
    ),
    "a file of several plans loaded as one": (
        lambda e: Plan.load(write(e.tmp_path / "c.yml", "plans: {}")),
        ValueError,
        "holds several plans; load it with annchain.Chain.load",
    ),
    "a chain file with other keys": (
        lambda e: Chain.load(write(e.tmp_path / "c.yml", "plans: {}\nextra: 1")),
        ValueError,
        r"has only 'plans', not \['extra'\]",
    ),
    "an empty plan file": (lambda e: Plan.load(write(e.tmp_path / "p.yml", "")), ValueError, "holds no plan"),
    "an empty chain file": (lambda e: Chain.load(write(e.tmp_path / "p.yml", "")), ValueError, "holds no plan"),
    "writing an in-memory input": (
        lambda e: Plan({"bag": e.bag}, []).to_dict(),
        ValueError,
        r"input 'bag' is an in-memory Bag; write it to a path first",
    ),
    "writing a default no file holds": (
        lambda e: Plan({"bag": e.bag}, [{"step": odd_default, "inputs": {"bag": "bag"}}]).steps[0].to_dict(),
        ValueError,
        r"tests:odd_default: the default of how, <object .*>, cannot be written",
    ),
    "the one path of several": (lambda e: InputPaths([e.stored, e.stored]).path, ValueError, "has several paths"),
    "no paths": (lambda e: InputPaths([]), ValueError, "InputPaths needs a path"),
}


@pytest.mark.parametrize(("do", "error", "message"), list(FAILS.values()), ids=list(FAILS))
def test_a_mistake_fails_with_what_is_wrong(e, do, error, message):
    with pytest.raises(error, match=message):
        do(e)
