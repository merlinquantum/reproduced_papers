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
def test_tiny_run_writes_contract_artifacts(tmp_path, optimizer):
    original_cwd = Path.cwd()
    try:
        run_dir = run_from_project(
            PROJECT_DIR,
            [
                "--config",
                "configs/smoke_reduced.json",
                "--optimizer",
                optimizer,
                "--outdir",
                str(tmp_path),
            ],
        )
    finally:
        os.chdir(original_cwd)

    for name in ("run.log", "run_status.json", "config_snapshot.json", "metrics.json"):
        assert (run_dir / name).is_file(), name
    status = json.loads((run_dir / "run_status.json").read_text())
    assert status["status"] == "COMPLETED"
    metrics = json.loads((run_dir / "metrics.json").read_text())
    assert len(metrics["cost_curve"]) == 6
    assert metrics["cost_curve"][-1] < metrics["cost_curve"][0] + 1.0
