import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from threading import Barrier

import anndata as ad
import pytest

from annchain import (
    AnnDataPort,
    Chain,
    Plan,
    PlanError,
    TypedPort,
    implementation,
    register_implementation,
    register_type,
    step,
)
from annchain._cli import main
from annchain._run import run_step
from annchain.types import PATH_REFERENCE


@dataclass(frozen=True)
class Runs:
    labels: tuple[str, ...]


def read_runs(path):
    manifest = path / "manifest.json" if path.is_dir() else path
    names = json.loads(manifest.read_text())
    if path.is_dir():
        return Runs(tuple((path / name).read_text() for name in names))
    return Runs(tuple(names))


def write_bundle(value, path):
    path.mkdir()
    files = []
    for index, label in enumerate(value.labels):
        member = f"run-{index}.txt"
        (path / member).write_text(label)
        files.append(member)
    (path / "manifest.json").write_text(json.dumps(files))


def write_json(value, path):
    path.write_text(json.dumps(value.labels))


JSON = register_type("artifact-tests:json", lambda value: isinstance(value, Runs), writer=write_json)
BUNDLE = register_type("artifact-tests:bundle", lambda value: isinstance(value, Runs), writer=write_bundle)


@step("tests:emit_artifact", inputs={}, outputs={"runs": TypedPort((JSON, BUNDLE))}, impl="json")
def emit():
    return Runs(("first", "second"))


register_implementation(emit, produces={"runs": JSON})
implementation(emit, name="bundle", produces={"runs": BUNDLE})(emit.__wrapped__)


@step(
    "tests:read_artifact",
    inputs={"runs": TypedPort(PATH_REFERENCE)},
    outputs={"summary": AnnDataPort(fields=[["uns", "count"]])},
    impl="test",
)
def consume(runs):
    labels = read_runs(Path(runs.path)).labels
    assert labels == ("first", "second")
    return ad.AnnData(uns={"count": len(labels)})


@pytest.mark.parametrize(("impl", "name"), [("json", "runs.json"), ("bundle", "runs")])
def test_artifact_passes_between_plans(tmp_path, impl, name):
    artifact = tmp_path / name
    summary = tmp_path / "summary.zarr"
    first = Plan({}, [{"step": emit, "inputs": {}, "impl": impl}], write={"runs": artifact})
    last = Plan(
        {"runs": {"plan": "prepare"}},
        [{"step": consume, "inputs": {"runs": "runs"}}],
        write={"summary": summary},
    )
    chain = Chain({"prepare": first, "finish": last})
    assert first.written("runs") == str(artifact)
    assert chain.run() == ["prepare", "finish"]
    assert ad.read_zarr(summary).uns["count"] == 2
    with pytest.raises(PlanError, match="outputs are written once"):
        first.run()


def test_standalone_cli_artifact_round_trip(tmp_path):
    artifact = tmp_path / "runs.json"
    output = tmp_path / "summary.zarr"
    main(["run", "tests:emit_artifact", "--impl", "json", "-o", f"runs={artifact}"])
    main(["run", "tests:read_artifact", "--input", "runs", str(artifact), "-o", f"summary={output}"])
    assert ad.read_zarr(output).uns["count"] == 2


def test_a_path_input_is_opened_by_its_step_with_checked_parameters(tmp_path):
    @step(
        "tests:read_delimited_artifact",
        inputs={"runs": TypedPort(PATH_REFERENCE)},
        outputs={"summary": AnnDataPort(fields=[["uns", "count"]])},
        impl="test",
    )
    def read_delimited(runs, *, delimiter):
        labels = Path(runs.path).read_text().split(delimiter)
        assert labels == ["first", "second"]
        return ad.AnnData(uns={"count": len(labels)})

    source = tmp_path / "runs.txt"
    source.write_text("first;second")
    steps = [{"step": "tests:read_delimited_artifact", "inputs": {"runs": "runs"}, "delimiter": ";"}]
    target = tmp_path / "plan.zarr"
    plan_file = tmp_path / "plan.yml"
    Plan({"runs": str(source)}, steps, {"summary": target}).to_yaml(plan_file)
    assert Plan.load(plan_file).inputs == {"runs": str(source)}
    Plan.load(plan_file).run()

    standalone = tmp_path / "standalone.zarr"
    run_step(read_delimited, {"runs": source}, {"summary": standalone}, {"delimiter": ";"})
    cli = tmp_path / "cli.zarr"
    main(
        [
            "run",
            "tests:read_delimited_artifact",
            "--input",
            "runs",
            str(source),
            "--set",
            "delimiter=;",
            "-o",
            f"summary={cli}",
        ]
    )
    override = tmp_path / "override.zarr"
    main(["chain", "-f", str(plan_file), "--input", f"runs={source}", "--write", f"summary={override}"])
    for output in (target, standalone, cli, override):
        assert ad.read_zarr(output).uns["count"] == 2

    with pytest.raises(PlanError, match=r"takes no parameter \['delim'\]"):
        Plan({"runs": str(source)}, [{**steps[0], "delim": ";"}]).check()

    kind = register_type(
        "artifact-tests:delimited",
        lambda value: isinstance(value, Runs),
        writer=lambda runs, path: path.write_text(";".join(runs.labels)),
    )

    @step("tests:write_delimited_artifact", inputs={}, outputs={"runs": TypedPort(kind)}, impl="test")
    def write_delimited():
        return Runs(("first", "second"))

    emitted = tmp_path / "emitted.txt"
    chain = Chain(
        {
            "write": Plan({}, [{"step": write_delimited, "inputs": {}}], {"runs": emitted}),
            "read": Plan({"runs": {"plan": "write"}}, steps),
        }
    )
    chain.check()
    assert chain.resolved("read").inputs["runs"] == str(emitted)
    assert chain.run() == ["write", "read"]
    with pytest.raises(PlanError, match=r"is \{plan: <name>\}"):
        Chain({"write": chain.plans["write"], "read": Plan({"runs": {"plan": "write", "kwargs": {}}}, steps)}).check()


def test_a_staged_reference_is_the_staged_path(tmp_path):
    source = tmp_path / "staged.json"
    source.write_text(json.dumps(["first", "second"]))
    summary = tmp_path / "summary.zarr"
    chain = Chain(
        {
            "prepare": Plan(
                {}, [{"step": emit, "inputs": {}, "impl": "json"}], write={"runs": tmp_path / "unstaged.json"}
            ),
            "finish": Plan(
                {"runs": {"plan": "prepare"}},
                [{"step": consume, "inputs": {"runs": "runs"}}],
                write={"summary": summary},
            ),
        }
    )
    chain.staged["finish", "runs"] = str(source)
    assert chain.resolved("finish").inputs == {"runs": str(source)}
    assert chain.run(only="finish") == ["finish"]
    assert ad.read_zarr(summary).uns["count"] == 2


def test_writer_must_be_unambiguous_and_registered(tmp_path):
    unwritten = register_type("artifact-tests:transient", lambda value: isinstance(value, int))

    @step("tests:transient_artifact", inputs={}, outputs={"value": TypedPort(unwritten)}, impl="test")
    def transient():
        return 42

    @step("tests:ambiguous_artifact", inputs={}, outputs={"value": TypedPort((JSON, BUNDLE))}, impl="test")
    def ambiguous():
        raise AssertionError("an ambiguous writer must be rejected before the implementation runs")

    path = tmp_path / "out"
    assert transient() == 42
    for fn, pattern in ((transient, "no writer"), (ambiguous, "single produced type")):
        with pytest.raises(PlanError, match=pattern):
            Plan({}, [{"step": fn, "inputs": {}}], write={"value": path}).check()
        with pytest.raises(ValueError, match=pattern):
            run_step(fn, {}, {"value": path}, {})
    assert not path.exists()


@pytest.mark.parametrize("standalone", [False, True])
def test_failed_writer_removes_partial_and_preceding_artifacts(tmp_path, standalone):
    def fail(value, path):
        path.write_text("partial")
        raise RuntimeError("writer failed")

    broken = register_type(f"artifact-tests:broken-{standalone}", lambda value: isinstance(value, Runs), writer=fail)

    @step(
        "tests:failed_artifact", inputs={}, outputs={"first": TypedPort(JSON), "second": TypedPort(broken)}, impl="test"
    )
    def produce():
        return {"first": Runs(("first",)), "second": Runs(("second",))}

    write = {name: tmp_path / f"{name}.json" for name in ("first", "second")}
    with pytest.raises(RuntimeError, match="writer failed"):
        if standalone:
            run_step(produce, {}, write, {})
        else:
            Plan({}, [{"step": produce, "inputs": {}}], write=write).run()
    assert list(tmp_path.iterdir()) == []


def test_concurrent_file_artifact_writers_cannot_clobber_one_another(tmp_path):
    barrier = Barrier(2)

    def write(value, path):
        assert path.name == "runs.json"
        path.write_text(str(value))
        barrier.wait(timeout=10)

    form = register_type("artifact-tests:race", lambda value: isinstance(value, int), writer=write)

    @step("tests:race_artifact", inputs={}, outputs={"artifact": TypedPort(form)}, impl="test")
    def produce(*, value):
        return value

    target = tmp_path / "runs.json"
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(run_step, produce, {}, {"artifact": target}, {"value": value}) for value in (1, 2)]
    assert sum(future.exception() is None for future in futures) == 1
    assert sum(isinstance(future.exception(), FileExistsError) for future in futures) == 1
    assert target.read_text() in ("1", "2")
    assert list(tmp_path.iterdir()) == [target]


def test_a_registered_type_keeps_its_writer():
    def is_int(value):
        return isinstance(value, int)

    name = register_type("artifact-tests:owned", is_int, writer=write_json)
    with pytest.raises(ValueError, match="already registered"):
        register_type(name, is_int, writer=write_bundle)
    assert register_type(name, is_int, writer=write_json) == name  # re-importing the same module is fine
