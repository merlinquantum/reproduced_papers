from __future__ import annotations

import json
import os

import pytest
from common import PROJECT_DIR, build_project_cli_parser

from runtime_lib import run_from_project


def test_cli_help_exits_cleanly():
    parser, _ = build_project_cli_parser()
    with pytest.raises(SystemExit) as exc:
        parser.parse_args(["--help"])
    assert exc.value.code == 0


def test_smoke_config_runs_end_to_end(tmp_path):
    """Run the reduced smoke config through the shared runtime (needs MNIST)."""
    original_cwd = os.getcwd()
    try:
        run_dir = run_from_project(
            PROJECT_DIR,
            ["--config", "configs/smoke_reduced.json", "--outdir", str(tmp_path)],
        )
    finally:
        os.chdir(original_cwd)
    for name in (
        "run.log",
        "run_status.json",
        "config_snapshot.json",
        "metrics.json",
        "final_parameters.pt",
    ):
        assert (run_dir / name).is_file(), name
    status = json.loads((run_dir / "run_status.json").read_text())
    assert status["status"] == "COMPLETED"
    metrics = json.loads((run_dir / "metrics.json").read_text())
    assert metrics["parameter_counts"] == {"pole": 2, "angle": 80}
    assert len(metrics["history"]["test_accuracy"]) == 2
    assert 0.0 <= metrics["final_test_accuracy"] <= 1.0
