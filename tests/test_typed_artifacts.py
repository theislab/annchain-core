import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from threading import Barrier

import anndata as ad
import pytest
import zarr

from annchain import Chain, Plan, PlanError, anndata, implementation, port, register_implementation, register_type, step
from annchain._cli import main
from annchain._run import run_step
from annchain.types import PATH_REFERENCE, ZARR_GROUP, PathReference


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


JSON = register_type(
    "artifact-tests:json",
    lambda value: isinstance(value, Runs),
    opener=read_runs,
    writer=write_json,
)
BUNDLE = register_type(
    "artifact-tests:bundle", lambda value: isinstance(value, Runs), opener=read_runs, writer=write_bundle
)


@step("emit_artifact", inputs={}, outputs={"runs": port((JSON, BUNDLE))})
def emit():
    return Runs(("first", "second"))


register_implementation(emit, produces={"runs": JSON})
implementation(emit, name="bundle", produces={"runs": BUNDLE})(emit.__wrapped__)


@step("read_artifact", inputs={"runs": port((JSON, BUNDLE))}, outputs={"summary": anndata(fields=[["uns", "count"]])})
def consume(runs):
    assert runs.labels == ("first", "second")
    return ad.AnnData(uns={"count": len(runs.labels)})


@pytest.mark.parametrize(("impl", "type_id", "name"), [("reference", JSON, "runs.json"), ("bundle", BUNDLE, "runs")])
def test_artifact_passes_between_plans(tmp_path, impl, type_id, name):
    artifact = tmp_path / name
    summary = tmp_path / "summary.zarr"
    first = Plan({}, [{"step": emit, "inputs": {}, "impl": impl}], write={"runs": artifact})
    last = Plan(
        {"runs": {"plan": "prepare"}},
        [{"step": consume, "inputs": {"runs": "runs"}}],
        write={"summary": summary},
    )
    chain = Chain({"prepare": first, "finish": last})
    assert first.written("runs") == {"type": type_id, "path": str(artifact)}
    assert chain.run() == ["prepare", "finish"]
    assert ad.read_zarr(summary).uns["count"] == 2
    with pytest.raises(PlanError, match="outputs are written once"):
        first.run()


def test_standalone_cli_artifact_round_trip(tmp_path):
    artifact = tmp_path / "runs.json"
    output = tmp_path / "summary.zarr"
    main(["run", "emit_artifact", "--impl", "reference", "-o", f"runs={artifact}"])
    main(["run", "read_artifact", "--input", "runs", JSON, str(artifact), "-o", f"summary={output}"])
    assert ad.read_zarr(output).uns["count"] == 2


def test_typed_source_opener_kwargs_across_entry_points(tmp_path):
    calls = []

    def open_runs(path, *, delimiter):
        calls.append((path, delimiter))
        return Runs(tuple(path.read_text().split(delimiter)))

    kind = register_type(
        "artifact-tests:delimited",
        lambda value: isinstance(value, Runs),
        opener=open_runs,
        writer=lambda runs, path: path.write_text(";".join(runs.labels)),
    )

    @step(
        "read_delimited_artifact", inputs={"runs": port(kind)}, outputs={"summary": anndata(fields=[["uns", "count"]])}
    )
    def read_delimited(runs):
        assert runs.labels == ("first", "second")
        return ad.AnnData(uns={"count": len(runs.labels)})

    source = tmp_path / "runs.txt"
    source.write_text("first;second")
    inputs = {"runs": {"type": kind, "path": str(source), "kwargs": {"delimiter": ";"}}}
    steps = [{"step": "read_delimited_artifact", "inputs": {"runs": "runs"}}]
    target = tmp_path / "plan.zarr"
    plan_file = tmp_path / "plan.yml"
    plan = Plan(inputs, steps, {"summary": target})
    plan.to_yaml(plan_file)
    assert Plan.load(plan_file).inputs == inputs
    Plan.load(plan_file).check()
    assert calls == []
    Plan.load(plan_file).run()

    standalone = tmp_path / "standalone.zarr"
    run_step(read_delimited, inputs, {"summary": standalone}, {})
    cli = tmp_path / "cli.zarr"
    main(["run", "read_delimited_artifact", "--input", "runs", json.dumps(inputs["runs"]), "-o", f"summary={cli}"])
    for output in (target, standalone, cli):
        assert ad.read_zarr(output).uns["count"] == 2

    override = tmp_path / "override.zarr"
    main(["chain", "-f", str(plan_file), "--input", f"runs={source}", "--write", f"summary={override}"])
    assert ad.read_zarr(override).uns["count"] == 2
    assert calls == [(source, ";")] * 4

    with pytest.raises(PlanError, match="typed input kwargs must be a mapping with string keys"):
        Plan({"runs": inputs["runs"] | {"kwargs": [";"]}}, steps).check()

    @step("write_delimited_artifact", inputs={}, outputs={"runs": port(kind)})
    def write_delimited():
        return Runs(("first", "second"))

    emitted = tmp_path / "emitted.txt"
    chain = Chain(
        {
            "write": Plan({}, [{"step": write_delimited, "inputs": {}}], {"runs": emitted}),
            "read": Plan({"runs": {"plan": "write", "kwargs": {"delimiter": ";"}}}, steps),
        }
    )
    chain.check()
    assert chain.resolved("read").inputs["runs"] == {**inputs["runs"], "path": str(emitted)}
    assert chain.run() == ["write", "read"]
    assert calls[-1] == (emitted, ";")


def test_step_opens_a_group_from_a_path_reference(tmp_path):
    path = tmp_path / "runs.zarr"
    zarr.open_group(path, mode="w").create_group("runs").attrs["count"] = 2

    @step("choose_group_store", inputs={}, outputs={"source": port(PATH_REFERENCE)})
    def choose():
        return PathReference(path)

    @step("check_open_group", inputs={"group": port(ZARR_GROUP)})
    def check(group):
        assert group.read_only
        assert group.path == "runs"
        assert group.attrs["count"] == 2

    steps = [
        {"step": choose, "inputs": {}},
        {"step": "open_group", "inputs": {"source": "source"}, "kwargs": {"path": "runs"}},
        {"step": check, "inputs": {"group": "group"}},
    ]
    Plan({}, steps).run()
    Plan({"group": {"type": ZARR_GROUP, "path": path, "kwargs": {"path": "runs"}}}, steps[-1:]).run()


def test_staged_artifact_path_keeps_the_producer_type(tmp_path):
    source = tmp_path / "staged.json"
    source.write_text(json.dumps(["first", "second"]))
    summary = tmp_path / "summary.zarr"
    chain = Chain(
        {
            "prepare": Plan(
                {}, [{"step": emit, "inputs": {}, "impl": "reference"}], write={"runs": tmp_path / "unstaged.json"}
            ),
            "finish": Plan(
                {"runs": {"plan": "prepare"}},
                [{"step": consume, "inputs": {"runs": "runs"}}],
                write={"summary": summary},
            ),
        }
    )
    chain.staged["finish", "runs"] = str(source)
    assert chain.resolved("finish").inputs == {"runs": {"type": JSON, "path": str(source)}}
    assert chain.run(only="finish") == ["finish"]
    assert ad.read_zarr(summary).uns["count"] == 2


def test_writer_must_be_unambiguous_and_registered(tmp_path):
    unwritten = register_type("artifact-tests:transient", lambda value: isinstance(value, int))

    @step("transient_artifact", inputs={}, outputs={"value": port(unwritten)})
    def transient():
        return 42

    @step("ambiguous_artifact", inputs={}, outputs={"value": port((JSON, BUNDLE))})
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

    @step("failed_artifact", inputs={}, outputs={"first": port(JSON), "second": port(broken)})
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

    @step("race_artifact", inputs={}, outputs={"artifact": port(form)})
    def produce(*, value):
        return value

    target = tmp_path / "runs.json"
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(run_step, produce, {}, {"artifact": target}, {"value": value}) for value in (1, 2)]
    assert sum(future.exception() is None for future in futures) == 1
    assert sum(isinstance(future.exception(), FileExistsError) for future in futures) == 1
    assert target.read_text() in ("1", "2")
    assert list(tmp_path.iterdir()) == [target]


def test_a_registered_type_keeps_its_opener_and_writer():
    def is_int(value):
        return isinstance(value, int)

    name = register_type("artifact-tests:owned", is_int, writer=write_json)
    with pytest.raises(ValueError, match="already registered"):
        register_type(name, is_int, writer=write_bundle)
    assert register_type(name, is_int, writer=write_json) == name  # re-importing the same module is fine
