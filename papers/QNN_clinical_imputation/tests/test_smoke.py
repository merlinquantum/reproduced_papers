from __future__ import annotations

import json
import os
from pathlib import Path

from common import PROJECT_DIR

from runtime_lib import run_from_project


def test_shared_runtime_runs_the_smoke_config(tmp_path):
    original_cwd = Path.cwd()
    try:
        run_dir = run_from_project(
            PROJECT_DIR,
            [
                "--config",
                "configs/smoke.json",
                "--n-folds",
                "2",
                "--outdir",
                str(tmp_path),
            ],
        )
    finally:
        os.chdir(original_cwd)

    status = json.loads((run_dir / "run_status.json").read_text(encoding="utf-8"))
    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    assert status["status"] == "COMPLETED"
    assert status["dataset"]["name"] == "synthetic"
    assert set(metrics["summary"]) == {
        "actual",
        "mean",
        "missforest",
        "hybrid_8q_layerwise",
        "dense_8",
    }
    assert (run_dir / "training_curves.json").is_file()
    log = (run_dir / "run.log").read_text(encoding="utf-8")
    assert log.count("RUN_STARTED") == 1
    assert log.count("RUN_COMPLETED") == 1
