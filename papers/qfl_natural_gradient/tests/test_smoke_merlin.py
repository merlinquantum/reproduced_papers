"""Tiny runs of the MerLin adaptation through the shared runtime."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from common import PROJECT_DIR, REPO_ROOT
from lib.data import mnist_raw_dir

from runtime_lib import run_from_project

pytestmark = pytest.mark.skipif(
    not (
        mnist_raw_dir({"data_root": str(REPO_ROOT / "data")})
        / "train-images-idx3-ubyte.gz"
    ).is_file(),
    reason="MNIST archives not present under data/qfl_natural_gradient (see the README Data section)",
)


@pytest.mark.parametrize("optimizer", ["fqngd", "adam"])
def test_merlin_tiny_run(tmp_path, optimizer):
    original_cwd = Path.cwd()
    try:
        run_dir = run_from_project(
            PROJECT_DIR,
            [
                "--config",
                "configs/smoke_merlin.json",
                "--optimizer",
                optimizer,
                "--outdir",
                str(tmp_path),
            ],
        )
    finally:
        os.chdir(original_cwd)
    metrics = json.loads((run_dir / "metrics.json").read_text())
    assert (
        json.loads((run_dir / "run_status.json").read_text())["status"] == "COMPLETED"
    )
    log_text = (run_dir / "run.log").read_text()
    assert "DATASET_READY" in log_text and "METRICS_WRITTEN" in log_text
    assert metrics["backend"] == "merlin"
    report = metrics["photonic"]
    assert report["computation_space"] == "UNBUNCHED" and report["photon_number"] == 4
    assert report["number_of_modes"] == 8 and sum(report["input_state"]) == 4
    assert len(metrics["cost_curve"]) == 4
