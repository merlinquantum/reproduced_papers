from __future__ import annotations

import json
import os
from pathlib import Path

from common import PROJECT_DIR, requires_mnist

from runtime_lib import run_from_project


def run_config(config_name: str, tmp_path: Path, *extra: str) -> Path:
    original_cwd = Path.cwd()
    try:
        return run_from_project(
            PROJECT_DIR,
            ["--config", f"configs/{config_name}", "--outdir", str(tmp_path), *extra],
        )
    finally:
        os.chdir(original_cwd)


@requires_mnist
def test_reduced_esqfl_run_writes_all_artifacts(tmp_path):
    run_dir = run_config("esqfl_reduced.json", tmp_path)
    for name in ("run.log", "run_status.json", "config_snapshot.json", "metrics.json"):
        assert (run_dir / name).is_file(), name
    status = json.loads((run_dir / "run_status.json").read_text())
    assert status["status"] == "COMPLETED"
    metrics = json.loads((run_dir / "metrics.json").read_text())
    assert len(metrics["history"]["test"]) == 3
    assert len(metrics["final_test"]["accuracy"]) == 3


@requires_mnist
def test_vanilla_qfl_baseline_runs(tmp_path):
    run_dir = run_config(
        "vanilla_qfl_original.json",
        tmp_path,
        "--rounds",
        "2",
        "--local-iterations",
        "1",
        "--num-devices",
        "3",
    )
    metrics = json.loads((run_dir / "metrics.json").read_text())
    assert (
        metrics["scheme"] == "single_message"
        and metrics["architecture"] == "rotation_cnot"
    )
