from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from common import PROJECT_DIR

from runtime_lib import run_from_project


def _run(tmp_path: Path, *args: str) -> Path:
    original_cwd = Path.cwd()
    try:
        return run_from_project(PROJECT_DIR, [*args, "--outdir", str(tmp_path)])
    finally:
        os.chdir(original_cwd)


def _completed_run(run_dir: Path) -> dict:
    status = json.loads((run_dir / "run_status.json").read_text())
    assert status["status"] == "COMPLETED", status
    for name in ("run.log", "config_snapshot.json", "metrics.json"):
        assert (run_dir / name).exists(), name
    log = (run_dir / "run.log").read_text()
    assert log.count("RUN_STARTED") == 1 and log.count("DATASET_READY") == 1
    return json.loads((run_dir / "metrics.json").read_text())


def _completed_sweep(sweep_dir: Path) -> dict:
    status = json.loads((sweep_dir / "sweep_status.json").read_text())
    assert status["status"] == "COMPLETED", status
    assert len(status["runs"]) == status["expected_runs"]
    for entry in status["runs"]:
        run_metrics = _completed_run(sweep_dir / entry["run_dir"])
        assert run_metrics["candidate"] == entry["candidate"]
        assert (sweep_dir / entry["run_log"]).read_text().count("TRAINING_STARTED") == 1
    return json.loads((sweep_dir / status["summary_path"]).read_text())


def test_table3_reduced_sweep(tmp_path):
    summary = _completed_sweep(
        _run(
            tmp_path,
            "--config",
            "configs/table3_stride_accuracy_reduced.json",
            "--epochs",
            "1",
        )
    )
    assert {record["model"] for record in summary["records"]} == {
        "linear_cpnn",
        "qcnnfs",
    }
    exact = [
        r
        for r in summary["records"]
        if r["model"] == "qcnnfs" and r["qae_bits"] == "exact" and r["shots"] == "exact"
    ]
    assert exact and all(r["agreement_with_classical"] == 1.0 for r in exact)


def test_table3_classical_candidates_cover_baselines(tmp_path):
    summary = _completed_sweep(
        _run(
            tmp_path,
            "--config",
            "configs/table3_stride_accuracy_reduced.json",
            "--variant",
            "classical",
            "--epochs",
            "1",
        )
    )
    assert {r["model"] for r in summary["records"]} == {
        "logistic",
        "majority",
        "leaky_relu_cpnn",
    }


def test_fig6_sweep_writes_losses(tmp_path):
    sweep_dir = _run(
        tmp_path,
        "--experiment",
        "fig6_cpnn_vs_ccnn",
        "--variant",
        "classical",
        "--epochs",
        "2",
    )
    summary = _completed_sweep(sweep_dir)
    assert {r["model"] for r in summary["records"]} == {"cpnn", "ccnn"}
    assert len((sweep_dir / "losses.csv").read_text().splitlines()) > 1


def test_resource_audit_run(tmp_path):
    metrics = _completed_run(_run(tmp_path, "--experiment", "resource_audit"))
    assert metrics["rows"]
    assert all(row["conv_registers"]["total"] > 0 for row in metrics["rows"])


@pytest.mark.slow
def test_circuit_correctness_run(tmp_path):
    metrics = _completed_run(_run(tmp_path, "--experiment", "circuit_correctness"))
    assert metrics["all_passed"], metrics["checks"]


def test_photonic_stride_sweep_shard(tmp_path):
    summary = _completed_sweep(
        _run(
            tmp_path,
            "--config",
            "configs/photonic_stride_accuracy_merlin.json",
            "--epochs",
            "1",
            "--lr",
            "0.01",
            "--shard",
            "0/10",
        )
    )
    assert {r["model"] for r in summary["records"]} == {"photonic_qcnn"}
    assert {r["split"] for r in summary["records"]} == {"test_subset", "test"}
    assert summary["hardware"][0]["photons"] == 2


def test_noise_scaling_reduced_sweep(tmp_path):
    summary = _completed_sweep(
        _run(
            tmp_path,
            "--config",
            "configs/noise_size_scaling_reduced.json",
            "--epochs",
            "1",
        )
    )
    records = summary["records"]
    assert {(r["sigma"], r["parameters"]) for r in records} == {
        (0.0, 16),
        (0.0, 60),
        (0.2, 16),
        (0.2, 60),
    }
    assert all(0 < r["mean_acceptance"] <= 1 for r in records)
