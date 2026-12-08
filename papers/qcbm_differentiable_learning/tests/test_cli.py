from __future__ import annotations

import pytest
from common import build_project_cli_parser, load_runtime_ready_config


def test_cli_help_exits_cleanly():
    parser, _ = build_project_cli_parser()
    with pytest.raises(SystemExit) as exc:
        parser.parse_args(["--help"])
    assert exc.value.code == 0


def test_train_and_evaluate_writes_evidence(tmp_path):
    from qcbm_differentiable_learning.lib import runner as tpl_runner

    cfg = load_runtime_ready_config()
    run_dir = tmp_path / "run"
    run_dir.mkdir()

    tpl_runner.train_and_evaluate(cfg, run_dir)

    assert (run_dir / "metrics.json").exists(), (
        "Expected structured metrics to be written"
    )
    assert (run_dir / "run_status.json").exists(), "Expected run status to be written"
