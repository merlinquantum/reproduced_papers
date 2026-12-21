from __future__ import annotations

import json

import pytest
from common import build_project_cli_parser, load_runtime_ready_config


def test_cli_help_exits_cleanly():
    parser, _ = build_project_cli_parser()
    with pytest.raises(SystemExit) as exc:
        parser.parse_args(["--help"])
    assert exc.value.code == 0


def test_cli_exposes_paper_flags():
    parser, _ = build_project_cli_parser()
    args = parser.parse_args(["--missing-rate", "0.5", "--n-folds", "4"])
    assert args.missing_rate == 0.5
    assert args.n_folds == 4


def test_defaults_run_writes_evidence(tmp_path):
    from lib import runner as imputation_runner

    cfg = load_runtime_ready_config()
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "config_snapshot.json").write_text("{}", encoding="utf-8")

    imputation_runner.train_and_evaluate(cfg, run_dir)

    status = json.loads((run_dir / "run_status.json").read_text(encoding="utf-8"))
    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    assert status["status"] == "COMPLETED"
    assert metrics["summary"]["max_per_parameter_shift_error"] < 1e-10
    assert metrics["summary"]["max_last_layer_parallel_gradient_error"] < 1e-10
    assert metrics["summary"]["max_parity_gradient"] < 1e-10


def test_failed_run_records_error(tmp_path):
    from lib import runner as imputation_runner

    cfg = load_runtime_ready_config()
    cfg["gradient_check"]["n_qubits"] = [6]
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "config_snapshot.json").write_text("{}", encoding="utf-8")

    with pytest.raises(ValueError, match="power of two"):
        imputation_runner.train_and_evaluate(cfg, run_dir)
    status = json.loads((run_dir / "run_status.json").read_text(encoding="utf-8"))
    assert status["status"] == "FAILED"
    assert status["error"]["type"] == "ValueError"
