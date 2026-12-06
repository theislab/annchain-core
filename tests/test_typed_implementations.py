import anndata as ad
import dask.array as da
import numpy as np
import pandas as pd
import pytest
import zarr
from anndata._io.specs.registry import IORegistryError

from annchain import (
    ALL,
    AnnDataPort,
    Chain,
    DataFramePort,
    Plan,
    PlanError,
    TypedPort,
    X,
    implementation,
    register_implementation,
    register_type,
    run_step,
    step,
)
from annchain.types import CSR_DATASET, DASK_CSR, NUMPY, SCIPY_CSR, TYPES, _Type, accepts

SCALED = ("layers", "scaled")


@step(
    "tests:typed_scale",
    inputs={"adata": AnnDataPort(reads=[X])},
    outputs={"adata": AnnDataPort(writes=[SCALED])},
    impl="scipy",
)
def scale(adata):
    adata.layers["scaled"] = adata.X * 2


register_implementation(scale, accepts={"adata": {X: SCIPY_CSR}}, produces={"adata": {SCALED: SCIPY_CSR}})


@implementation(
    scale,
    name="stream",
    accepts={"adata": {X: DASK_CSR}},
    produces={"adata": {SCALED: DASK_CSR}},
)
def scale_stream(adata):
    assert isinstance(adata.X, da.Array)
    adata.layers["scaled"] = adata.X * 2


implementation(
    scale,
    name="either",
    accepts={"adata": {X: (SCIPY_CSR, DASK_CSR)}},
    produces={"adata": {SCALED: (SCIPY_CSR, DASK_CSR)}},
)(scale.__wrapped__)


@step(
    "tests:typed_sum",
    inputs={"adata": AnnDataPort(reads=["use"])},
    outputs={"adata": AnnDataPort(writes=[["obs", "sums"]])},
    impl="test",
)
def sum_rows(adata, *, use=SCALED):
    adata.obs["sums"] = np.asarray(adata.layers[use[1]].sum(axis=1)).ravel()


register_implementation(sum_rows, accepts={"adata": {"use": SCIPY_CSR}})


@step("tests:typed_dense_only", inputs={"adata": AnnDataPort(reads=[SCALED])}, impl="test")
def dense_only(adata):
    raise AssertionError("an incompatible consumer must not run")


register_implementation(dense_only, accepts={"adata": {SCALED: NUMPY}})


def bind(fn, **extra):
    return {"step": fn, "inputs": {"adata": "cells"}, **extra}


def test_requires_an_explicit_materialization_step_for_an_eager_consumer(base, adata):
    produce = bind(scale, impl="stream")
    with pytest.raises(PlanError, match="incompatible with later readers"):
        Plan({"cells": base}, [produce, bind(sum_rows)]).check()

    ready = ("layers", "scaled_csr")
    steps = [
        produce,
        bind("annchain:add_materialized", use=SCALED, out=ready, form=SCIPY_CSR),
        bind(sum_rows, use=ready),
    ]
    result = Plan({"cells": base}, steps).run()["cells"]
    assert isinstance(result.layers["scaled"], da.Array)
    assert accepts(result.layers["scaled_csr"], (SCIPY_CSR,))
    np.testing.assert_array_equal(result.obs["sums"], np.asarray(adata.X.sum(axis=1)).ravel() * 2)


def test_omitted_impl_runs_the_decorated_function(base, tmp_path):
    assert Plan({"cells": base}, [bind(scale)]).check()[0].implementation.name == "scipy"
    with pytest.raises(PlanError, match="unknown implementation 'gpu'; available: scipy, stream, either"):
        Plan({"cells": base}, [bind(scale, impl="gpu")]).check()


def test_checks_declared_output_and_persistence(base, tmp_path):
    with pytest.raises(PlanError, match="compatible with later readers"):
        Plan({"cells": base}, [bind(scale, impl="stream"), bind(dense_only)]).check()
    with pytest.raises(PlanError, match="compatible with later readers"):
        Chain({"main": Plan({"cells": base}, [bind(scale, impl="stream"), bind(dense_only)])}).check()
    expected = ad.read_zarr(base).X.toarray() * 2
    for impl in ("scipy", "stream", "either"):
        for named in (False, True):
            target = tmp_path / f"{impl}-{named}.zarr"
            output = {"path": target, "fields": [SCALED]} if named else target
            Plan({"cells": base}, [bind(scale, impl=impl)], write={"cells": output}).run()
            np.testing.assert_array_equal(ad.read_zarr(target).layers["scaled"].toarray(), expected)
    target = tmp_path / "standalone.zarr"
    run_step(scale, {"adata": base}, {"adata": target}, {}, impl="stream")
    np.testing.assert_array_equal(ad.read_zarr(target).layers["scaled"].toarray(), expected)


RUNS = register_type("tests:runs-v1", lambda value: isinstance(value, tuple) and value == ("run0", "run1"))


@step(
    "tests:typed_read_runs",
    inputs={"root": TypedPort("annchain:zarr-group")},
    outputs={"runs": TypedPort(RUNS)},
    impl="test",
)
def read_runs(root):
    assert root.read_only
    return tuple(sorted(root.group_keys()))


@step(
    "tests:typed_consume_runs",
    inputs={"runs": TypedPort((RUNS, "annchain:zarr-group"))},
    impl="runs",
)
def consume_runs(runs):
    assert runs == ("run0", "run1")


register_implementation(consume_runs, accepts={"runs": RUNS})


@implementation(consume_runs, name="group", accepts={"runs": "annchain:zarr-group"})
def consume_group(runs):
    assert runs.read_only
    assert tuple(sorted(runs.group_keys())) == ("run0", "run1")


def test_named_registered_ports_from_yaml(tmp_path):
    root = zarr.open_group(tmp_path / "runs.zarr", mode="w")
    root.create_group("run1")
    root.create_group("run0")
    path = tmp_path / "plan.yml"
    path.write_text("""\
inputs:
  root: {type: 'annchain:zarr-group', path: runs.zarr}
steps:
  - {step: tests:typed_read_runs, inputs: {root: root}}
  - {step: tests:typed_consume_runs, impl: runs, inputs: {runs: runs}}
  - {step: tests:typed_consume_runs, impl: group, inputs: {runs: root}}
""")
    plan = Plan.load(path)
    assert plan.run()["runs"] == ("run0", "run1")


def test_whole_dataframe_read_is_a_copy():
    @step("tests:typed_review_frame", inputs={"frame": DataFramePort(reads=ALL)}, impl="test")
    def inspect_frame(frame):
        frame.iloc[0, 0] = 4

    frame = pd.DataFrame({"value": [1]})
    inspect_frame(frame)
    assert frame.iloc[0, 0] == 1


@pytest.mark.parametrize(
    ("forms", "message"),
    [
        ({"cells": {X: SCIPY_CSR}}, "unknown accepts ports"),
        ({"adata": {"typo": SCIPY_CSR}}, "unknown accepts field parameter 'typo'"),
        ({"adata": {X: "tests:unknown"}}, "unknown type IDs"),
        ({"adata": {SCALED: SCIPY_CSR}}, "outside the step contract"),
        ({"adata": {X: SCIPY_CSR, "use": DASK_CSR}}, "conflicting forms"),
    ],
)
def test_invalid_form_declarations_fail_at_binding(forms, message, adata):
    @step("tests:typed_bad_forms", inputs={"adata": AnnDataPort(reads=["use"])}, impl="test")
    def consume(adata, *, use=X):
        raise AssertionError("an invalid implementation must not run")

    register_implementation(consume, accepts=forms)
    with pytest.raises(PlanError, match=message):
        Plan({"cells": adata}, [bind(consume)]).check()


def test_optional_field_form_is_omitted_when_parameter_is_none(adata):
    @step("tests:typed_optional_form", inputs={"adata": AnnDataPort(reads=["use"])}, impl="test")
    def consume(adata, *, use=None):
        assert adata.X is None

    register_implementation(consume, accepts={"adata": {"use": SCIPY_CSR}})
    Plan({"cells": adata}, [bind(consume)]).run()


def test_loads_backed_csr_for_field_reads_and_rejects_impossible_h5ad(base, adata, tmp_path):
    import anndata as ad

    @step("tests:typed_dataset", inputs={"adata": AnnDataPort(reads=[X])}, impl="test")
    def consume(adata):
        assert isinstance(adata.X, ad.abc.CSRDataset)

    register_implementation(consume, accepts={"adata": {X: CSR_DATASET}})
    Plan({"cells": base}, [bind(consume)]).run()
    run_step(consume, {"adata": base}, {}, {})
    adata.write_h5ad(path := tmp_path / "cells.h5ad")
    with pytest.raises(PlanError, match=r"cells.h5ad.*expected.*csr-dataset"):
        Plan({"cells": path}, [bind(consume)]).check()
    with pytest.raises(PlanError, match=r"cells.h5ad.*expected.*dask-scipy-csr"):
        Plan({"cells": path}, [bind(scale, impl="stream")]).check()


def test_backed_reader_shares_one_explicitly_materialized_field(base, monkeypatch):
    conversions = []
    dataset_type = type(ad.io.sparse_dataset(zarr.open_group(base, mode="r")["X"]))
    original = dataset_type.to_memory

    def to_memory(self):
        conversions.append(self)
        return original(self)

    monkeypatch.setattr(dataset_type, "to_memory", to_memory)

    @step("tests:mixed_backing", inputs={"adata": AnnDataPort(reads=[X])}, impl="test")
    def backed(adata):
        assert isinstance(adata.X, ad.abc.CSRDataset)
        assert not conversions

    @step("tests:mixed_unconstrained", inputs={"adata": AnnDataPort(reads=[X])}, impl="test")
    def unconstrained(adata):
        assert isinstance(adata.X, ad.abc.CSRDataset)
        assert not conversions

    @step("tests:mixed_csr", inputs={"adata": AnnDataPort(reads=["use"])}, impl="test")
    def in_memory(adata, *, use=X):
        value = adata.X if use == X else adata.layers[use[1]]
        assert accepts(value, (SCIPY_CSR,))

    register_implementation(backed, accepts={"adata": {X: CSR_DATASET}})
    register_implementation(in_memory, accepts={"adata": {"use": SCIPY_CSR}})
    with pytest.raises(PlanError, match=r"expected .*csr-dataset.*expected .*scipy-csr"):
        Plan({"cells": base}, [bind(backed), bind(in_memory)]).check()

    ready = ("layers", "csr")
    steps = [
        bind(backed),
        bind(unconstrained),
        bind("annchain:add_materialized", use=X, out=ready, form=SCIPY_CSR),
        bind(in_memory, use=ready),
        bind(in_memory, use=ready),
    ]
    Plan({"cells": base}, steps).run()
    assert len(conversions) == 1

    live = ad.AnnData(ad.io.sparse_dataset(zarr.open_group(base, mode="r")["X"]))
    with pytest.raises(TypeError, match="expected .*scipy-csr"):
        Plan({"cells": live}, [bind(in_memory)]).run()
    assert len(conversions) == 1


def test_chain_checks_existing_field_before_writing_an_overlay(base, tmp_path):
    @step(
        "tests:typed_unmodified_overlay",
        inputs={"adata": AnnDataPort()},
        outputs={"adata": AnnDataPort(writes=[["uns", "tag"]])},
        impl="test",
    )
    def tag(adata):
        adata.uns["tag"] = 1

    @step("tests:typed_unmodified_dense", inputs={"adata": AnnDataPort(reads=[X])}, impl="test")
    def requires_dense(adata):
        raise AssertionError("an incompatible step must not run")

    register_implementation(requires_dense, accepts={"adata": {X: NUMPY}})
    target = tmp_path / "overlay.zarr"
    chain = Chain(
        {
            "first": Plan({"cells": base}, [bind(tag)], {"cells": target}),
            "last": Plan({"cells": {"plan": "first"}}, [bind(requires_dense)]),
        }
    )
    with pytest.raises(PlanError, match=r"plan 'last'.*scipy-csr.*numpy"):
        chain.run()
    assert not target.exists()


@pytest.mark.parametrize("standalone", [False, True])
def test_a_nested_value_anndata_cannot_write_leaves_nothing_written(base, tmp_path, standalone):
    @step(
        "tests:typed_nested_unwritable",
        inputs={"adata": AnnDataPort()},
        outputs={"adata": AnnDataPort(writes=[["uns", "nested"]])},
        impl="test",
    )
    def produce(adata):
        adata.uns["nested"] = {"blocks": da.ones(2), "labels": {"a", "b"}}  # anndata has no writer for a set

    target = tmp_path / "nested.zarr"
    with pytest.raises(IORegistryError, match="writing <class 'set'>"):
        if standalone:
            run_step(produce, {"adata": base}, {"adata": target}, {})
        else:
            Plan({"cells": base}, [bind(produce)], write={"cells": target}).run()
    assert not target.exists()


def test_unsupported_field_fails_in_anndata_and_rolls_back(base, tmp_path):
    count, group = ("uns", "count"), ("uns", "group")

    @step(
        "tests:typed_unwritable_field",
        inputs={"adata": AnnDataPort()},
        outputs={"adata": AnnDataPort(writes=[count, group])},
        impl="test",
    )
    def produce(adata):
        adata.uns["count"] = 1
        adata.uns["group"] = zarr.open_group(base, mode="r")

    good, bad = tmp_path / "good.zarr", tmp_path / "bad.zarr"
    plan = Plan(
        {"cells": base},
        [bind(produce)],
        write={"cells": [{"path": good, "fields": [count]}, {"path": bad, "fields": [group]}]},
    )
    plan.check()
    with pytest.raises(IORegistryError, match="No method registered for writing.*Group"):
        plan.run()
    assert list(tmp_path.iterdir()) == [base]


def test_zarr_opener_options_select_a_read_only_subgroup(tmp_path):
    path = tmp_path / "runs.zarr"
    group = zarr.open_group(path, mode="w").create_group("runs")
    group.create_group("run0")
    group.create_group("run1")

    plan = Plan(
        {"root": {"type": "annchain:zarr-group", "path": path, "kwargs": {"path": "runs"}}},
        [{"step": read_runs, "inputs": {"root": "root"}}],
    )
    assert plan.run()["runs"] == ("run0", "run1")


def test_zarr_sources_stay_read_only(tmp_path):
    path = tmp_path / "runs.zarr"
    zarr.open_group(path, mode="w")
    plan = Plan(
        {"root": {"type": "annchain:zarr-group", "path": path, "kwargs": {"mode": "r+"}}},
        [{"step": read_runs, "inputs": {"root": "root"}}],
    )
    with pytest.raises(ValueError, match="read-only"):
        plan.run()


def test_anndata_field_checks_ignore_unrelated_registered_matchers(base, monkeypatch):
    monkeypatch.setitem(TYPES, "tests:strings", _Type(lambda value: value.startswith("x"), None, None))
    Plan({"cells": base}, [bind(scale, impl="scipy")]).run()


def test_typed_source_checks_its_opener_result(tmp_path):
    wrong = register_type("tests:wrong-opener", lambda value: isinstance(value, tuple), opener=lambda path: np.zeros(1))

    @step("tests:typed_wrong_opener", inputs={"value": TypedPort((wrong, NUMPY))}, impl="test")
    def consume(value):
        raise AssertionError("an invalid source must not reach a step")

    source = tmp_path / "input"
    source.touch()
    plan = Plan(
        {"value": {"type": wrong, "path": source}},
        [{"step": consume, "inputs": {"value": "value"}}],
    )
    plan.check()
    with pytest.raises(TypeError, match="opener for 'tests:wrong-opener' returned ndarray"):
        plan.run()
