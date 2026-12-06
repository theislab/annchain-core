import os
import subprocess
import sys

import anndata as ad
import numpy as np


def test_cli_handoff_to_legacy_entry_point(adata, tmp_path):
    adata.write_zarr(tmp_path / "cells.zarr")
    plugin = tmp_path / "plugin"
    info = plugin / "external_steps-1.0.dist-info"
    info.mkdir(parents=True)
    (info / "METADATA").write_text("Name: external-steps\nVersion: 1.0\n")
    (info / "entry_points.txt").write_text(
        "[annchain.steps]\ntests:external_total = typed_provider\ntests:external_mean = legacy_provider\n"
    )
    (plugin / "typed_provider.py").write_text("""\
import dask.array as da
from annchain import X, AnnDataPort, implementation, step
from annchain.types import DASK_CSR

@step("tests:external_total", inputs={"adata": AnnDataPort(reads=[X])},
      outputs={"adata": AnnDataPort(writes=[["uns", "total"]])}, impl="test")
def total(adata):
    raise AssertionError("the plan selects the streaming implementation")

@implementation(total, name="stream", accepts={"adata": {X: DASK_CSR}})
def stream(adata):
    assert isinstance(adata.X, da.Array)
    adata.uns["total"] = float(adata.X.compute().sum())
""")
    (plugin / "legacy_provider.py").write_text("""\
from annchain import AnnDataPort, step

@step("tests:external_mean", inputs={"adata": AnnDataPort(reads=[["uns", "total"]])},
      outputs={"adata": AnnDataPort(writes=[["uns", "mean"]])}, impl="test")
def mean(adata):
    adata.uns["mean"] = adata.uns["total"] / (adata.n_obs * adata.n_vars)
""")
    config = tmp_path / "chain.yml"
    config.write_text("""\
plans:
  prepare:
    inputs: {cells: cells.zarr}
    steps: [{step: tests:external_total, impl: stream, inputs: {adata: cells}}]
    write: {cells: totals.zarr}
  analyze:
    inputs: {cells: {plan: prepare}}
    steps: [{step: tests:external_mean, inputs: {adata: cells}}]
    write: {cells: means.zarr}
""")
    pythonpath = os.pathsep.join([str(plugin), *sys.path])
    for plan in ("prepare", "analyze"):
        result = subprocess.run(
            [sys.executable, "-m", "annchain._cli", "chain", "-f", str(config), "--plan", plan],
            cwd=tmp_path,
            env={**os.environ, "PYTHONPATH": pythonpath},
            capture_output=True,
            text=True,
            timeout=90,
            check=False,
        )
        assert result.returncode == 0, result.stderr
    np.testing.assert_allclose(ad.read_zarr(tmp_path / "means.zarr").uns["mean"], adata.X.mean())
