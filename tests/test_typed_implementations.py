import dask.array as da
import numpy as np
import pandas as pd
import pytest
import zarr

from annchain import (
    ALL,
    Chain,
    Plan,
    PlanError,
    X,
    anndata,
    dataframe,
    implementation,
    port,
    register_implementation,
    register_type,
    run_step,
    step,
)
from annchain.types import DASK_CSR, NUMPY, SCIPY_CSR

SCALED = ("layers", "scaled")


@step(
    "typed_scale",
    inputs={"adata": anndata(reads=[X])},
    outputs={"adata": anndata(writes=[SCALED])},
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
    "typed_sum",
    inputs={"adata": anndata(reads=[SCALED])},
    outputs={"adata": anndata(writes=[["obs", "sums"]])},
)
def sum_rows(adata):
    adata.obs["sums"] = np.asarray(adata.layers["scaled"].sum(axis=1)).ravel()


register_implementation(sum_rows, accepts={"adata": {SCALED: SCIPY_CSR}})


@step("typed_dense_only", inputs={"adata": anndata(reads=[SCALED])})
def dense_only(adata):
    raise AssertionError("an incompatible consumer must not run")


register_implementation(dense_only, accepts={"adata": {SCALED: NUMPY}})


def bind(fn, **extra):
    return {"step": fn, "inputs": {"adata": "cells"}, **extra}


def test_selects_lazy_producer_and_materializes_for_eager_consumer(base, adata):
    result = Plan({"cells": base}, [bind(scale, impl="stream"), bind(sum_rows)]).run()["cells"]
    assert isinstance(result.layers["scaled"], da.Array)
    np.testing.assert_array_equal(result.obs["sums"], np.asarray(adata.X.sum(axis=1)).ravel() * 2)


def test_requires_impl_for_steps_with_alternatives(base, tmp_path):
    with pytest.raises(PlanError, match="specify impl"):
        Plan({"cells": base}, [bind(scale)]).check()
    with pytest.raises(ValueError, match="specify impl"):
        run_step(scale, {"adata": base}, {"adata": tmp_path / "out.zarr"}, {})


def test_checks_declared_output_and_persistence(base, tmp_path):
    with pytest.raises(PlanError, match="compatible with later readers"):
        Plan({"cells": base}, [bind(scale, impl="stream"), bind(dense_only)]).check()
    with pytest.raises(PlanError, match="compatible with later readers"):
        Chain({"main": Plan({"cells": base}, [bind(scale, impl="stream"), bind(dense_only)])}).check()
    target = tmp_path / "out.zarr"
    for impl in ("stream", "either"):
        for output in (target, {"path": target, "fields": [SCALED]}):
            with pytest.raises(PlanError, match=rf"out.zarr.*scaled.*typed_scale/{impl}.*explicit materialization"):
                Plan({"cells": base}, [bind(scale, impl=impl)], write={"cells": output}).check()
    with pytest.raises(TypeError, match="materialize lazy output"):
        run_step(scale, {"adata": base}, {"adata": target}, {}, impl="stream")
    assert not target.exists()
    Plan({"cells": base}, [bind(scale, impl="reference")], write={"cells": target}).run()
    assert target.exists()


RUNS = register_type("tests:runs-v1", lambda value: isinstance(value, tuple) and value == ("run0", "run1"))


@step("typed_read_runs", inputs={"root": port("annchain:zarr-group")}, outputs={"runs": port(RUNS)})
def read_runs(root):
    assert root.read_only
    return tuple(sorted(root.group_keys()))


@step(
    "typed_consume_runs",
    inputs={"runs": port((RUNS, "annchain:zarr-group"))},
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
  - {step: typed_read_runs, inputs: {root: root}}
  - {step: typed_consume_runs, impl: reference, inputs: {runs: runs}}
  - {step: typed_consume_runs, impl: group, inputs: {runs: root}}
""")
    plan = Plan.load(path)
    assert plan.run()["runs"] == ("run0", "run1")


def test_whole_dataframe_read_is_a_copy():
    @step("typed_review_frame", inputs={"frame": dataframe(reads=ALL)})
    def inspect_frame(frame):
        frame.iloc[0, 0] = 4

    frame = pd.DataFrame({"value": [1]})
    inspect_frame(frame)
    assert frame.iloc[0, 0] == 1
