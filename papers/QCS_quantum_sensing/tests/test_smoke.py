"""End-to-end run through the shared runtime with the tiny smoke config."""

from __future__ import annotations

import json
import os
from pathlib import Path

from common import PROJECT_DIR

from runtime_lib import run_from_project


def test_smoke_config_runs_through_shared_runtime(tmp_path):
    original_cwd = Path.cwd()
    try:
        run_dir = run_from_project(
            PROJECT_DIR,
            [
                "--config",
                "configs/smoke_reduced.json",
                "--outdir",
                str(tmp_path / "out"),
                "--data-root",
                str(tmp_path / "data"),
            ],
        )
    finally:
        os.chdir(original_cwd)

    status = json.loads((run_dir / "run_status.json").read_text())
    assert status["status"] == "COMPLETED"
    assert status["log_path"] == "run.log" and status["metrics_path"] == "metrics.json"
    metrics = json.loads((run_dir / "metrics.json").read_text())
    assert len(metrics["candidates"]) == 2 * 2  # restarts x rounds
    log = (run_dir / "run.log").read_text()
    for event in (
        "RUN_STARTED",
        "DATASET_READY",
        "TRAINING_STARTED",
        "TRAIN_EPOCH_COMPLETED",
        "EVALUATION_COMPLETED",
        "METRICS_WRITTEN",
        "RUN_COMPLETED",
    ):
        assert event in log, event
