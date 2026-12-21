"""End-to-end runner smoke test on a tiny regression config."""

from __future__ import annotations

import copy
import json

from common import load_runtime_ready_config
from lib.runner import train_and_evaluate


def test_runner_writes_contract_artifacts(tmp_path):
    cfg = copy.deepcopy(load_runtime_ready_config())
    cfg["data"]["regression"].update(
        n_train=6, n_validation=10, n_test=20, shots=200, n_trajectories=2
    )
    cfg["model"].update(n_train_grid=[6], ridge_grid=[0.05, 0.5], kernels=["gaussian"])
    cfg["label_sources"] = ["mitigated"]
    train_and_evaluate(cfg, tmp_path)
    for name in ("run.log", "run_status.json", "config_snapshot.json", "metrics.json"):
        assert (tmp_path / name).is_file(), name
    status = json.loads((tmp_path / "run_status.json").read_text())
    assert status["status"] == "COMPLETED"
    assert status["metrics_path"] == "metrics.json"
    log = (tmp_path / "run.log").read_text()
    for event in (
        "RUN_STARTED",
        "DATASET_READY",
        "TRAINING_STARTED",
        "EVALUATION_COMPLETED",
        "METRICS_WRITTEN",
        "RUN_COMPLETED",
    ):
        assert event in log
    metrics = json.loads((tmp_path / "metrics.json").read_text())
    assert metrics["evidence_level"].startswith("V4")
