"""End-to-end runs through the shared runtime with tiny settings."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from common import PROJECT_DIR
from cost_function_barren_plateaus.lib.experiments import EXPERIMENTS
from cost_function_barren_plateaus.lib.runner import _SELECTIONS

from runtime_lib import run_from_project

REQUIRED_ARTIFACTS = (
    "run.log",
    "run_status.json",
    "config_snapshot.json",
    "metrics.json",
)


def _run(argv: list[str]) -> Path:
    original_cwd = Path.cwd()
    try:
        return run_from_project(PROJECT_DIR, argv)
    finally:
        os.chdir(original_cwd)


def _assert_completed(run_dir: Path) -> dict:
    for name in REQUIRED_ARTIFACTS:
        assert (run_dir / name).exists(), name
    status = json.loads((run_dir / "run_status.json").read_text())
    assert status["status"] == "COMPLETED"
    assert status["metrics_path"] == "metrics.json"
    assert status["selection"]["direction"] in {"minimize", "maximize"}
    log = (run_dir / "run.log").read_text()
    assert log.count("RUN_STARTED") == 1 and log.count("RUN_COMPLETED") == 1
    return json.loads((run_dir / "metrics.json").read_text())


def test_every_experiment_declares_a_selection():
    assert set(_SELECTIONS) == set(EXPERIMENTS)
    for selection in _SELECTIONS.values():
        assert set(selection) == {"name", "direction", "split", "checkpoint"}
        assert selection["direction"] in {"minimize", "maximize"}


def test_defaults_run_end_to_end(tmp_path):
    metrics = _assert_completed(_run(["--outdir", str(tmp_path)]))
    assert metrics["experiment"] == "warmup_variance"


def test_smoke_training_run(tmp_path):
    run_dir = _run(
        ["--config", "configs/smoke_training.json", "--outdir", str(tmp_path)]
    )
    metrics = _assert_completed(run_dir)
    assert metrics["iterations"] >= 1
    assert (run_dir / "iterations.csv").exists()
    assert (run_dir / "training_curve.png").exists()
    log = (run_dir / "run.log").read_text()
    assert "TRAINING_STARTED" in log and "TRAIN_ITERATION_COMPLETED" in log


@pytest.mark.parametrize(
    "experiment",
    ["narrow_gorge", "haar_variance", "autoencoder_variance", "faithfulness"],
)
def test_other_experiments_run_with_defaults(tmp_path, experiment):
    metrics = _assert_completed(
        _run(["--experiment", experiment, "--outdir", str(tmp_path)])
    )
    assert metrics["experiment"] == experiment


def test_float32_is_rejected_with_failed_status(tmp_path):
    with pytest.raises(ValueError, match="float64"):
        _run(["--dtype", "float32", "--outdir", str(tmp_path)])
    (run_dir,) = tmp_path.glob("run_*")
    status = json.loads((run_dir / "run_status.json").read_text())
    assert status["status"] == "FAILED" and "float64" in status["error"]["message"]
