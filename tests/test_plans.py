import json
import os
import re
import subprocess
import sys
import weakref
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import toy
from toy import Bag

from annchain_core import (
    Chain,
    InputPaths,
    OutputPath,
    Plan,
    PlanError,
    register_type,
    step,
)
from annchain_core.fields import SameFieldsAs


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


def test_chain_keeps_resolved_targets_when_an_earlier_plan_replaces_a_symlink(tmp_path):
    old, dest = tmp_path / "old", tmp_path / "dest"
    old.mkdir()
    dest.mkdir()
    (old / "link").symlink_to(dest, target_is_directory=True)
    first = Plan({}, [{"step": write_dirs, "target": OutputPath(old, overwrite=True)}])
    later = Plan({}, [{"step": write_dirs, "target": old / "link" / "child"}])
    targets = []

    def inspect(plan, steps):
        targets.append(steps[0].targets["target"])

    Chain({"first": first, "later": later}).run(preflight=inspect)
    assert targets == [old, dest / "child"]
    assert (dest / "child" / "new").exists()
    assert not (old / "link").exists()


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
        Plan({"bag": bag}, [{"step": lazy_writer, "inputs": {"bag": "bag"}, "target": tmp_path / "x.json"}]).run()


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
    c.plans["use"].steps[1].params["src"] = ["zz"]
    with pytest.raises(PlanError, match=r"plan 'use': step 2 .*reads \['\[zz\]'\]"):
        c.check()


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
    assert Plan({"bag": bag}, either_then_int(), returns={"got": None}).run() == {"got": 3}


def test_check_shows_an_overwrite_target(tmp_path):
    target = {"path": str(tmp_path / "d"), "overwrite": True}
    assert Plan({}, [{"step": write_dirs, "target": target}]).check()[0]["params"]["target"] == target


def test_a_plugin_from_an_entry_point_in_its_own_process(stored, tmp_path):
    plugin = tmp_path / "plugin"
    (info := plugin / "ext-1.0.dist-info").mkdir(parents=True)
    (info / "METADATA").write_text("Name: ext\nVersion: 1.0\n")
    (info / "entry_points.txt").write_text(
        "[annchain.steps]\next = ext_steps\ntests = toy\n"  # one entry point per package, not per step
    )
    (plugin / "ext_steps.py").write_text("""\
import numpy as np
from annchain_core import step
from toy import Bag

@step("ext:sum", reads={"bag": [["a"]]}, writes={"bag": [["s"]]})
def total(bag: Bag):
    "The sum of a."
    return {("s",): np.asarray([bag["a",].sum()])}
""")
    steps = [load_step(), {"step": "ext:sum", "inputs": {"bag": "bag"}}, save_step("s.json", [["s"]])]
    (f := tmp_path / "chain.yml").write_text(json.dumps({"inputs": {"raw": "in.json"}, "steps": steps}))
    tests = os.path.dirname(__file__)
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(plugin), tests, *sys.path])}
    run = subprocess.run(
        [sys.executable, "-c", "import sys; from annchain_core import Chain; Chain.load(sys.argv[1]).run()", str(f)],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert run.returncode == 0, run.stderr
    assert read(tmp_path / "s.json") == {"s": [6.0]}


def test_a_path_reference_made_by_hand_takes_strings(stored):
    assert set(Plan({"raw": InputPaths(str(stored))}, [load_step()], returns={"bag": None}).run()["bag"]) == {
        ("a",),
        ("m", "x"),
    }


def test_a_target_may_be_given_as_a_target(bag, tmp_path):
    Plan(
        {"bag": bag},
        [{"step": toy.save, "inputs": {"bag": "bag"}, "target": OutputPath(tmp_path / "o.json"), "fields": [["a"]]}],
    ).run()
    assert read(tmp_path / "o.json") == {"a": [0.0, 1.0, 2.0]}


def test_an_optional_output_path_is_written_when_given(bag, tmp_path):
    @step("tests:maybe_save", reads={"bag": ["fields"]})
    def maybe_save(bag: Bag, *, fields: list[tuple] | None = None, report: OutputPath | None = None):
        if report is not None:
            with report.path.open("x") as f:
                json.dump(sorted("/".join(k) for k in bag), f)

    spec = {"step": maybe_save, "inputs": {"bag": "bag"}}
    Plan({"bag": bag}, [dict(spec, fields=[["a"]], report=tmp_path / "r.json")]).run()
    assert read(tmp_path / "r.json") == ["a"]
    Plan({"bag": bag}, [spec]).run()  # neither given: reads the whole bag, writes nothing


@step("tests:shout", outputs={"loud": str})
def shout(word: str):
    """``word`` in capitals."""
    return word.upper()


def test_a_string_in_python_is_a_value(stored):
    plan = Plan({"w": "world"}, [{"step": shout, "inputs": {"word": "w"}}], returns={"loud": None})
    assert plan.run()["loud"] == "WORLD"


@step("tests:load_unseen", outputs={"bag": Bag})
def load_unseen(source: InputPaths):
    """A bag from a JSON file; its fields are known only once it is read."""
    return toy.load.fn(source)


def test_what_the_planner_cannot_see_is_checked_when_the_step_runs(stored):
    plan = Plan(
        {"raw": InputPaths(stored)}, [{"step": load_unseen, "inputs": {"source": "raw"}}, double_step(["zz"], ["b"])]
    )
    plan.check()
    with pytest.raises(ValueError, match=r"reads \['\[zz\]'\] of 'bag'"):
        plan.run()


def test_relative_paths_are_taken_from_where_the_plan_is_made(stored, tmp_path, monkeypatch):
    monkeypatch.chdir(stored.parent)
    plan = Plan({"raw": InputPaths("in.json")}, [load_step(), save_step("o.json", [["a"]])])
    (other := tmp_path / "other").mkdir()
    monkeypatch.chdir(other)
    plan.run()
    assert read(stored.parent / "o.json") == {"a": [1.0, 2.0, 3.0]}


@step("tests:copy_read", reads={"bag": [["a"]]}, outputs={"copy": SameFieldsAs("bag")})
def copy_read(bag: Bag):
    """A new bag of the fields read: ``a``."""
    return Bag(bag)


def test_a_field_an_earlier_step_writes_may_be_read(bag):
    @step("tests:unsaid", reads={"bag": [["a"]]}, writes={"bag": [["b"]]})
    def unsaid(bag: Bag):
        return {("b",): bag["a",] * 2}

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


def test_a_target_holds_the_reads_before_the_step_adds_fields(bag, tmp_path):
    @step("tests:save_and_add", reads_all=("bag",), writes={"bag": [["b"]]})
    def save_and_add(bag: Bag, *, target: OutputPath):
        target.path.write_text(json.dumps({"/".join(k): v.tolist() for k, v in bag.items()}))
        return {("b",): bag["a",]}

    target = tmp_path / "before.json"
    first = Plan(
        {"bag": bag}, [{"step": save_and_add, "inputs": {"bag": "bag"}, "target": target}], returns={"bag": [["b"]]}
    )
    later = Plan({"raw": InputPaths(target)}, [load_step(fields=[["b"]])])
    with pytest.raises(PlanError, match=r"plan 'later'.*reads .*\[b\]"):
        Chain({"first": first, "later": later}).check()
    assert not target.exists()
    assert ("b",) in first.run()["bag"]
    assert "b" not in read(target)


def test_a_load_of_an_existing_and_a_pending_path_sees_both(stored, tmp_path):
    first = Plan(
        {"raw": InputPaths(stored)},
        [load_step(), double_step(["a"], ["b"]), save_step(b := tmp_path / "b.json", [["b"]])],
    )
    both = {"both": InputPaths([stored, b])}
    Chain({"first": first, "later": Plan(both, [load_step("both", fields=[["m", "x"], ["b"]])])}).check()
    with pytest.raises(PlanError, match=r"plan 'later': step 1 .*reads \['\[c\]'\] of 'both'"):
        Chain({"first": first, "later": Plan(both, [load_step("both", fields=[["c"]])])}).check()


def test_a_load_of_a_target_an_earlier_plan_overwrites_sees_the_new_fields_not_the_old(stored, tmp_path):
    (target := tmp_path / "t.json").write_text(json.dumps({"old": [1.0]}))
    save = {"step": "tests:save", "inputs": {"bag": "bag"}, "target": {"path": str(target), "overwrite": True}}
    first = Plan({"raw": InputPaths(stored)}, [load_step(), save | {"fields": [["a"]]}])
    later = lambda fields: Plan({"t": InputPaths(target)}, [load_step("t", fields=fields)])
    Chain({"first": first, "later": later([["a"]])}).check()
    with pytest.raises(PlanError, match=r"plan 'later': step 1 .*reads \['\[old\]'\] of 't'"):
        Chain({"first": first, "later": later([["old"]])}).check()


def test_a_write_of_a_prefix_lets_a_later_step_read_under_it(bag):
    @step("tests:put_under", writes={"bag": ["out"]})
    def put_under(bag: Bag, *, out: tuple):
        return {(*out, "a"): np.ones(3)}

    @step("tests:read_one", reads={"bag": ["src"]})
    def read_one(bag: Bag, *, src: tuple): ...

    steps = [{"step": put_under, "inputs": {"bag": "bag"}, "out": ["u"]}]
    Plan({"bag": bag}, [*steps, {"step": read_one, "inputs": {"bag": "bag"}, "src": ["u", "a"]}]).run()
    with pytest.raises(PlanError, match=r"would overwrite \['\[u\]'\]"):
        Plan({"bag": bag}, [*steps, *steps]).check()


def test_one_value_under_two_names_is_refused(bag):
    with pytest.raises(PlanError, match=r"inputs 'a' and 'b' are one value"):
        Plan({"a": bag, "b": bag}, []).check()
    Plan({"n": 1, "m": 1}, []).check()


def test_check_does_not_build_in_memory_selections(bag, monkeypatch):
    def unexpected(*args):
        pytest.fail("checking a plan must not build an in-memory selection")

    monkeypatch.setattr(toy.BagFieldHandler, "select", unexpected)
    Plan({"bag": bag}, [double_step(["a"], ["b"]), double_step(["b"], ["c"])]).check()


def test_a_hook_failing_with_any_error_is_reported_with_every_other_problem(bag, stored):
    def positive(n):
        assert n > 0, "n must be positive"

    class BrokenPaths(InputPaths):
        pass

    class BrokenFieldHandler(toy.BagPathsFieldHandler):
        def fields(self, paths):
            raise RuntimeError("cannot read the header")

    register_type(BrokenPaths, name="tests:broken-paths", handler=BrokenFieldHandler())

    @step("tests:checked", reads={"bag": [["a"]]}, validate_params=positive)
    def checked(bag: Bag, *, n: int): ...

    @step("tests:load_broken", reads={"source": ["fields"]}, outputs={"bag": (Bag, SameFieldsAs("source"))})
    def load_broken(source: BrokenPaths, *, fields: list[tuple] | None = None):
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


def test_a_written_plan_names_every_parameter(stored, tmp_path):
    plan = Plan({"raw": InputPaths(stored)}, [load_step(), double_step(["a"], ["b"])])
    assert plan.to_dict()["steps"] == [
        {"step": "tests:load", "inputs": {"source": "raw"}, "fields": None},
        {"step": "tests:double", "inputs": {"bag": "bag"}, "src": ["a"], "out": ["b"]},
    ]
    plain = Plan({"n": 3}, [{"step": options, "inputs": {"bag": "n"}, "rename": {"a": "b"}, "k": np.int64(2)}])
    written = plain.steps[0].to_dict()  # a mapping and a numpy number, as YAML holds them
    assert (written["rename"], written["k"], type(written["k"])) == ({"a": "b"}, 2, int)
    assert Plan.from_dict({"inputs": {"n": 3}, "steps": []}).inputs == {"n": 3}  # a value that is no path stays one


def test_an_object_is_freed_after_its_last_reader_and_a_chain_drops_what_it_returns():
    made = []

    @step("tests:make_bag", outputs={"bag": Bag})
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
    assert Plan({}, steps, returns={"n": None}).run() == {"n": 0}  # bag is gone once copied
    Chain({"p": Plan({}, steps, returns={"bag": None})}).run()
    assert made[1]() is None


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
    "returns an object no input or step makes": (
        lambda e: Plan({"bag": e.bag}, [], returns={"nothing": None}),
        r"returns 'nothing', which no input or step makes",
    ),
    "returns a field the object lacks": (
        lambda e: Plan({"bag": e.bag}, [], returns={"bag": [["zz"]]}),
        r"returns \['\[zz\]'\] of 'bag', which no input or step provides",
    ),
    "returns fields of an opaque value": (
        lambda e: Plan({"xs": [1, 2]}, [], returns={"xs": [["a"]]}),
        r"returns fields of 'xs', of type list, which is returned whole; give null",
    ),
    "returns fields of paths": (
        lambda e: Plan({"src": toy.BagPaths(e.stored)}, [], returns={"src": [["a"]]}),
        r"returns fields of 'src', of type tests:bag-paths, which is returned whole; give null",
    ),
    "returns a field that does not parse": (
        lambda e: Plan({"bag": e.bag}, [], returns={"bag": ["a"]}),
        r"returns 'bag': a bag field is a list of names",
    ),
    "returns no fields": (lambda e: Plan({"bag": e.bag}, [], returns={"bag": []}), r"returns no fields of 'bag'"),
    "returns the empty field": (
        lambda e: Plan({"bag": e.bag}, [], returns={"bag": [[]]}),
        r"returns \[\] of 'bag', which is no field; give null",
    ),
    "returns while a step cannot be bound": (
        lambda e: Plan({"bag": e.bag}, [{"step": copy_read, "inputs": {"bag": "bag"}, "nope": 1}], returns={"x": None}),
        r"(?s)takes no parameter.*returns 'x', which no input or step makes",
    ),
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
        lambda e: Plan({"raw": str(e.stored)}, [load_step()]).check(),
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
        r"a plan has inputs, steps and returns, not \['extra'\]",
    ),
    "a file of several plans loaded as one": (
        lambda e: Plan.load(write(e.tmp_path / "c.yml", "plans: {}")),
        ValueError,
        "holds several plans; load it with annchain_core.Chain.load",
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


@pytest.mark.parametrize("returns", [{"bag": "a"}, ["bag"], {1: None}], ids=["string", "list", "non-string key"])
def test_invalid_returns(returns):
    with pytest.raises(ValueError, match="returns maps object names to"):
        Plan({}, [], returns=returns)


@pytest.mark.parametrize(("do", "error", "message"), list(FAILS.values()), ids=list(FAILS))
def test_a_mistake_fails_with_what_is_wrong(e, do, error, message):
    with pytest.raises(error, match=message):
        do(e)


@step("tests:make_any", outputs={"bag": Bag})
def make_any():
    """A bag whose fields are known once the step runs."""
    return Bag({("a",): np.ones(2), ("m", "x"): np.ones(2)})


@step("tests:copy_mx", reads={"bag": [["m", "x"]]}, outputs={"copy": SameFieldsAs("bag")})
def copy_mx(bag: Bag):
    return Bag(bag)


def test_returns_objects_as_they_end(bag, tmp_path):
    steps = [double_step(["a"], ["b"]), {"step": copy_read, "inputs": {"bag": "bag"}}, double_step(["b"], ["c"])]
    steps.append(save_step(tmp_path / "t.json", [["a"]]))
    got = Plan({"bag": bag}, steps, returns={"bag": [["c"], ["m"]], "copy": None}).run()
    assert set(got["bag"]) == {("c",), ("m", "x")}  # c added by the second writer; m a prefix
    assert got["bag"]["c",].tolist() == [0.0, 4.0, 8.0]
    assert set(got["copy"]) == {("a",)}  # copy is read by nothing, and kept to the end


def test_returns_round_trips_through_yaml(stored, tmp_path):
    d = {"inputs": {"src": str(stored)}, "steps": [load_step("src")]}
    assert "returns" not in Plan.from_dict(d).to_dict()
    plan = Plan.from_dict({**d, "returns": {"bag": (("a",),)}})
    assert plan.to_dict()["returns"] == {"bag": [["a"]]}  # tuples as lists
    plan.to_yaml(path := tmp_path / "plan.yml")
    loaded = Plan.load(path)
    assert loaded.returns == {"bag": [["a"]]}
    assert loaded.run()["bag"]["a",].tolist() == [1.0, 2.0, 3.0]


def test_without_returns_a_plan_returns_nothing(bag):
    assert Plan({"bag": bag}, [{"step": copy_read, "inputs": {"bag": "bag"}}]).run() == {}


@pytest.mark.parametrize("fields", [None, [["a"]]])
def test_a_missing_returned_field_fails_before_later_targets(tmp_path, fields):
    steps = [{"step": make_any}, save_step(tmp_path / "t.json", fields)]
    plan = Plan({}, steps, returns={"bag": [["zz"]]})
    plan.check()  # the bag's fields are known once make_any runs
    for run in (plan.run, Chain({"p": plan}).run):
        with pytest.raises(ValueError, match=r"returns \['\[zz\]'\] of 'bag', which it does not hold"):
            run()
        assert not (tmp_path / "t.json").exists()


def test_returns_a_prefix_of_a_field_known_only_at_run_time():
    steps = [{"step": make_any}, {"step": copy_mx, "inputs": {"bag": "bag"}}]
    assert set(Plan({}, steps, returns={"copy": [["m"]]}).run()["copy"]) == {("m", "x")}


def test_objects_come_back_in_the_order_returns_names_them():
    got = Plan({"xs": [1, 2]}, [{"step": make_any}], returns={"bag": None, "xs": None}).run()
    assert list(got) == ["bag", "xs"]  # xs is taken before make_any runs


def test_null_returns_all_fields_and_fields_a_selection(bag):
    for fields in (None, [["a"], ["m", "x"]]):
        whole = Plan({"bag": bag}, [], returns={"bag": fields}).run()["bag"]
        assert whole is not bag and whole.keys() == bag.keys()
        assert np.shares_memory(whole["a",], bag["a",])
    part = Plan({"bag": bag}, [], returns={"bag": [["a"]]}).run()["bag"]
    assert part is not bag and set(part) == {("a",)}


def test_a_whole_read_precedes_a_partial_return():
    @step("tests:whole_before_return")
    def whole(bag: Bag):
        assert set(bag) == {("a",), ("m", "x")}

    steps = [{"step": make_any}, {"step": whole, "inputs": {"bag": "bag"}}]
    assert set(Plan({}, steps, returns={"bag": [["a"]]}).run()["bag"]) == {("a",)}


def test_a_caller_input_returned_under_another_name_is_still_borrowed(bag):
    @step("tests:pass_through", outputs={"copy": Bag})
    def pass_through(value: object):
        return value

    steps = [{"step": pass_through, "inputs": {"value": "bag"}}, double_step(["a"], ["b"], obj="copy")]
    result = Plan({"bag": bag}, steps, returns={"copy": None}).run()
    assert ("b",) in result["copy"] and ("b",) not in bag


def test_finished_objects_are_dropped_without_selecting_empty_containers(bag, monkeypatch):
    select = toy.BagFieldHandler.select

    def record(self, value, fields):
        assert fields is None or fields
        return select(self, value, fields)

    monkeypatch.setattr(toy.BagFieldHandler, "select", record)
    Plan({"bag": bag}, [{"step": copy_read, "inputs": {"bag": "bag"}}]).run()


def test_returns_names_an_output_by_its_new_name(bag):
    steps = [{"step": copy_read, "inputs": {"bag": "bag"}, "outputs": {"copy": "kept"}}]
    assert set(Plan({"bag": bag}, steps, returns={"kept": [["a"]]}).run()["kept"]) == {("a",)}
    with pytest.raises(PlanError, match=r"returns 'copy', which no input or step makes"):
        Plan({"bag": bag}, steps, returns={"copy": None}).check()


@pytest.mark.parametrize("returns", [{}, {"bag": None}, {"bag": [["c"]]}])
def test_each_run_starts_from_the_same_input(bag, returns):
    plan = Plan({"bag": bag}, [double_step(["a"], ["b"]), double_step(["b"], ["c"])], returns=returns)
    for _ in range(2):
        result = plan.run()
        assert set(bag) == {("a",), ("m", "x")}
        assert result.keys() == returns.keys()
        if returns:
            expected = set(bag) | {("b",), ("c",)} if returns["bag"] is None else {("c",)}
            assert set(result["bag"]) == expected
            np.testing.assert_array_equal(result["bag"]["c",], [0, 4, 8])


def test_failure_after_a_write_leaves_the_input_unchanged(bag):
    @step("tests:fail_after_write", reads={"bag": [["b"]]})
    def fail(bag: Bag):
        assert ("b",) in bag
        raise RuntimeError("after b")

    plan = Plan({"bag": bag}, [double_step(["a"], ["b"]), {"step": fail, "inputs": {"bag": "bag"}}])
    with pytest.raises(RuntimeError, match="after b"):
        plan.run()
    assert ("b",) not in bag


def test_a_renamed_output_keeps_its_container_until_a_field_expires():
    made = []

    @step("tests:make_for_lifetime", outputs={"bag": Bag})
    def make():
        bag = Bag({("m", "x"): np.ones(2), ("m", "y"): np.zeros(2), ("a",): np.arange(2)})
        made.append(weakref.ref(bag))
        return bag

    @step("tests:read_all_before_prefix")
    def whole(bag: Bag):
        assert made[0]() is not None
        assert set(bag) == {("m", "x"), ("m", "y"), ("a",)}

    @step("tests:read_slot", reads={"bag": [["m"]]})
    def slot(bag: Bag):
        assert made[0]() is not None  # all fields still needed for the prefix read or the return
        assert set(bag) == {("m", "x"), ("m", "y")}

    @step("tests:after_slot", reads={"bag": [["a"]]})
    def after(bag: Bag):
        assert made[0]() is None
        assert set(bag) == {("a",)}

    steps = [{"step": make, "outputs": {"bag": "x"}}]
    steps.extend({"step": s, "inputs": {"bag": "x"}} for s in (whole, slot, after))
    assert set(Plan({}, steps, returns={"x": [["a"]]}).run()["x"]) == {("a",)}


def test_output_with_no_fields_to_drop_is_returned_without_rebuilding():
    made = []

    @step("tests:keep_bag", outputs={"bag": Bag})
    def make():
        bag = Bag({("m", "x"): np.ones(2)})
        made.append(weakref.ref(bag))
        return bag

    result = Plan({}, [{"step": make}], returns={"bag": [["m"]]}).run()
    assert result["bag"] is made[0]()


def test_unused_output_field_is_released_before_the_first_reader():
    unused = []

    @step("tests:make_extra", outputs={"bag": Bag})
    def make():
        extra = np.arange(2)
        unused.append(weakref.ref(extra))
        return Bag({("a",): np.ones(2), ("extra",): extra})

    @step("tests:first_reader", reads={"bag": [["a"]]})
    def first(bag: Bag):
        assert unused[0]() is None

    Plan({}, [{"step": make}, {"step": first, "inputs": {"bag": "bag"}}]).run()


@pytest.mark.parametrize(("src", "out"), [(["a"], ["m"]), (["m", "x"], ["a", "child"])])
def test_projection_cannot_hide_a_runtime_overwrite(stored, src, out):
    steps = [{"step": load_unseen, "inputs": {"source": "raw"}}, double_step(src, out)]
    plan = Plan({"raw": InputPaths(stored)}, steps)
    plan.check()
    with pytest.raises(ValueError, match="would overwrite"):
        plan.run()


@pytest.mark.parametrize("operation", ["check", "run"])
def test_preflight_sees_bound_steps_only_after_a_valid_plan(bag, operation):
    def inspect(plan, steps):
        (bound,) = steps
        assert plan.inputs["bag"] is bag
        assert bound.field_paths == {"src": ("a",), "out": ("b",)}
        raise PlanError("rejected by preflight")

    for src, error in [("a", "rejected by preflight"), ("missing", "reads .*missing")]:
        plan = Plan({"bag": bag}, [double_step([src], ["b"])])
        with pytest.raises(PlanError, match=error):
            getattr(plan, operation)(preflight=inspect)


@pytest.mark.parametrize("operation", ["check", "run"])
def test_chain_preflights_selected_plans_once_before_writing(bag, tmp_path, operation):
    path = tmp_path / "out.json"
    first = Plan({"bag": bag}, [save_step(path, [["a"]])])
    later = Plan({"raw": InputPaths(path)}, [load_step()])
    chain = Chain({"first": first, "later": later})
    seen = []

    def inspect(plan, steps):
        seen.append(plan)
        if plan is later:
            raise PlanError("refused")

    with pytest.raises(PlanError, match="plan 'later': refused"):
        getattr(chain, operation)(preflight=inspect)
    assert seen == [first, later] and not path.exists()
    seen.clear()
    getattr(chain, operation)(only="first", preflight=inspect)
    assert seen == [first]
    assert path.exists() == (operation == "run")


@pytest.mark.parametrize("operation", ["check", "run"])
def test_invalid_later_plan_skips_preflight_for_the_entire_chain(bag, operation):
    @step(f"tests:mixed_reads_{operation}", reads={"bag": ["use", "extra", ["required"]]})
    def mixed(bag: Bag, *, use: tuple, extra: list[tuple] | None = None):
        assert set(bag) == {("a",), ("m", "x"), ("required",)}

    later = Plan({"bag": bag}, [{"step": mixed, "inputs": {"bag": "bag"}, "use": ["missing"]}])
    chain = Chain({"first": Plan({}, []), "later": later})
    with pytest.raises(PlanError, match="plan 'later'.*reads .*missing.*required"):
        getattr(chain, operation)(preflight=lambda *_: pytest.fail("preflight ran before all plans passed"))

    bag["required",] = np.ones(3)
    valid = Plan({"bag": bag}, [{"step": mixed, "inputs": {"bag": "bag"}, "use": ["a"]}])
    assert valid.check()[0]["reads"] == {"bag": None}
    valid.run()


def test_run_passes_python_parameters_to_preflight_without_serializing():
    token = object()
    seen = []

    @step("tests:python_parameter")
    def take(*, value):
        assert value is token

    def inspect(plan, steps):
        seen.append(steps[0].params["value"])

    plan = Plan({}, [{"step": take, "value": token}])
    for subject in (plan, Chain({"one": plan})):
        seen.clear()
        subject.run(preflight=inspect)
        assert seen == [token]
        with pytest.raises(ValueError, match="cannot be written to a plan file"):
            subject.check(preflight=inspect)
        assert seen == [token, token]
