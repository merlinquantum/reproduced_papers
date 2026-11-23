"""End-to-end checks of the runner, the selection rules and the shared runtime."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
import torch
from common import PROJECT_DIR, load_runtime_ready_config
from lib.data import CLASSIFICATION_TASKS
from lib.runner import train_and_evaluate
from lib.training import accuracy, select_epochs

RUN_STATUS_KEYS = {
    "schema_version",
    "run_id",
    "sweep_id",
    "candidate",
    "seed",
    "repetition",
    "status",
    "started_at",
    "completed_at",
    "code",
    "dataset",
    "selection",
    "log_path",
    "config_path",
    "config_sha256",
    "metrics_path",
    "metrics_sha256",
    "error",
}


def _tiny_config(task: str) -> dict:
    cfg = load_runtime_ready_config()
    cfg["training"]["epochs"] = 3
    cfg["dataset"].update(
        {"task": task, "train_size": 64, "val_size": 32, "test_size": 32}
    )
    if task == "entanglement_entropy":
        cfg["dataset"]["entropy_threshold"] = 0.3
    if task == "polynomial":
        cfg["dataset"].update({"target": "lambda", "grid_points": 21})
        cfg["model"].update({"name": "restricted_su2_cnot", "layers": 1})
    return cfg


def _log_events(run_dir: Path) -> str:
    return (run_dir / "run.log").read_text(encoding="utf-8")


@pytest.mark.parametrize(
    "task", [*CLASSIFICATION_TASKS, "polynomial", "purity_regression"]
)
def test_tiny_run_writes_complete_artifacts(tmp_path, task):
    train_and_evaluate(_tiny_config(task), tmp_path)

    status = json.loads((tmp_path / "run_status.json").read_text())
    assert set(status) == RUN_STATUS_KEYS
    assert status["status"] == "COMPLETED"
    assert status["error"] is None
    assert status["log_path"] == "run.log" and status["metrics_path"] == "metrics.json"
    metrics = json.loads((tmp_path / "metrics.json").read_text())
    assert metrics["task"] == task
    assert (tmp_path / "config_snapshot.json").exists()
    assert (tmp_path / "predictions.npz").exists()

    log = _log_events(tmp_path)
    for event in ("RUN_STARTED", "DATASET_READY", "METRICS_WRITTEN", "RUN_COMPLETED"):
        assert log.count(event) == 1, event
    assert log.count("TRAIN_EPOCH_COMPLETED") == 3
    assert "EVALUATION_COMPLETED" in log and "RUN_FAILED" not in log


def test_classification_metrics_hold_all_selection_rules(tmp_path):
    train_and_evaluate(_tiny_config("purity"), tmp_path)
    metrics = json.loads((tmp_path / "metrics.json").read_text())
    assert set(metrics["selection_rules"]) == {
        "final_epoch",
        "best_validation",
        "best_test_reference",
    }
    assert metrics["model"]["parameter_count"] == 2 * 16 + 3 + 1
    for name in ("loss", "train_accuracy", "validation_accuracy", "test_accuracy"):
        assert len(metrics["curves"][name]) == 3


def test_regression_metrics_include_the_polynomial_ceiling(tmp_path):
    train_and_evaluate(_tiny_config("polynomial"), tmp_path)
    metrics = json.loads((tmp_path / "metrics.json").read_text())
    assert metrics["polynomial_degree"] == 1
    assert metrics["polynomial_least_squares_mse"] == pytest.approx(0.0, abs=1e-12)
    assert metrics["final_mse"] >= 0.0 and len(metrics["curves"]["loss"]) == 3


def test_same_seed_gives_identical_metrics(tmp_path):
    first, second = tmp_path / "a", tmp_path / "b"
    train_and_evaluate(_tiny_config("bloch_abs_z"), first)
    train_and_evaluate(_tiny_config("bloch_abs_z"), second)
    one = json.loads((first / "metrics.json").read_text())
    two = json.loads((second / "metrics.json").read_text())
    assert one["curves"] == two["curves"]


def test_runtime_failure_is_recorded_once_and_reraised(tmp_path):
    cfg = _tiny_config("purity")
    cfg["device"] = "not_a_device"
    with pytest.raises(RuntimeError):
        train_and_evaluate(cfg, tmp_path)
    status = json.loads((tmp_path / "run_status.json").read_text())
    assert status["status"] == "FAILED"
    assert status["error"]["type"] == "RuntimeError"
    log = _log_events(tmp_path)
    assert log.count("RUN_STARTED") == 1 and log.count("RUN_FAILED") == 1
    assert "RUN_COMPLETED" not in log


def test_missing_required_key_fails_before_the_run_starts(tmp_path):
    cfg = _tiny_config("purity")
    del cfg["evaluation"]
    with pytest.raises(KeyError, match="output_threshold"):
        train_and_evaluate(cfg, tmp_path)
    assert not (tmp_path / "run_status.json").exists()


def test_task_and_model_must_match(tmp_path):
    cfg = _tiny_config("purity")
    cfg["model"]["name"] = "restricted_su2_cnot"
    with pytest.raises(ValueError, match="needs model"):
        train_and_evaluate(cfg, tmp_path)


def test_select_epochs_breaks_ties_early_and_separates_the_rules():
    history = {
        "loss": [1.0, 0.8, 0.6, 0.5],
        "train_accuracy": [0.5, 0.6, 0.7, 0.8],
        "validation_accuracy": [0.5, 0.9, 0.9, 0.7],
        "test_accuracy": [0.4, 0.6, 0.95, 0.7],
    }
    chosen = select_epochs(history)
    assert chosen["final_epoch"]["epoch"] == 4
    assert chosen["best_validation"]["epoch"] == 2  # tie with epoch 3 -> earliest
    assert chosen["best_validation"]["test_accuracy"] == 0.6
    assert chosen["best_test_reference"]["epoch"] == 3
    assert chosen["best_test_reference"]["test_accuracy"] == 0.95


def test_accuracy_uses_the_output_threshold():
    outputs = torch.tensor([0.1, 0.5, 0.9, 0.4])
    labels = torch.tensor([0.0, 1.0, 1.0, 1.0])
    assert accuracy(outputs, labels, 0.5) == pytest.approx(0.75)
    assert accuracy(outputs, labels, 0.3) == pytest.approx(1.0)
    assert accuracy(outputs, labels, 0.95) == pytest.approx(0.25)


def test_shared_runtime_runs_the_default_config(tmp_path):
    from runtime_lib import run_from_project

    original_cwd = Path.cwd()
    try:
        run_dir = run_from_project(
            PROJECT_DIR, ["--epochs", "2", "--outdir", str(tmp_path)]
        )
    finally:
        os.chdir(original_cwd)
    status = json.loads((run_dir / "run_status.json").read_text())
    assert status["status"] == "COMPLETED"
    assert (run_dir / "metrics.json").exists()


def test_purity_regression_metrics_report_the_unexplained_variance(tmp_path):
    train_and_evaluate(_tiny_config("purity_regression"), tmp_path)
    metrics = json.loads((tmp_path / "metrics.json").read_text())
    assert metrics["kind"] == "regression" and metrics["target"] == "purity"
    assert metrics["model"]["name"] == "full_reupload"
    assert metrics["final_unexplained_variance_fraction"] == pytest.approx(
        metrics["final_mse"] / metrics["target_variance"]
    )
    assert "polynomial_least_squares_mse" not in metrics
    status = json.loads((tmp_path / "run_status.json").read_text())
    assert status["dataset"]["splits"] == {"train": 64}


def test_classification_loss_options():
    from lib.training import classification_loss

    outputs = torch.tensor([0.2, 0.9, -0.5])
    labels = torch.tensor([0.0, 1.0, 1.0])
    assert classification_loss(outputs, labels, "mse").item() == pytest.approx(
        torch.mean((outputs - labels) ** 2).item()
    )
    assert classification_loss(outputs, labels, "bce_logits").item() == pytest.approx(
        torch.nn.functional.binary_cross_entropy_with_logits(outputs, labels).item()
    )
    with pytest.raises(ValueError, match="Unknown loss"):
        classification_loss(outputs, labels, "hinge")


def test_bce_run_completes_and_records_the_loss(tmp_path):
    cfg = _tiny_config("bloch_abs_z")
    cfg["training"]["loss"] = "bce_logits"
    cfg["evaluation"]["output_threshold"] = 0.0
    train_and_evaluate(cfg, tmp_path)
    metrics = json.loads((tmp_path / "metrics.json").read_text())
    assert metrics["training"]["loss"] == "bce_logits"
    assert metrics["output_threshold"] == 0.0


def test_missing_or_unsupported_loss_fails_loudly(tmp_path):
    cfg = _tiny_config("purity")
    del cfg["training"]["loss"]
    with pytest.raises(KeyError, match="loss"):
        train_and_evaluate(cfg, tmp_path / "missing")
    regression = _tiny_config("polynomial")
    regression["training"]["loss"] = "bce_logits"
    with pytest.raises(ValueError, match="training.loss must be one of"):
        train_and_evaluate(regression, tmp_path / "regression")
