from __future__ import annotations

import json

import pytest
from common import build_project_cli_parser, load_runtime_ready_config

from runtime_lib.config import deep_update, load_config


def test_cli_help_exits_cleanly():
    parser, _ = build_project_cli_parser()
    with pytest.raises(SystemExit) as exc:
        parser.parse_args(["--help"])
    assert exc.value.code == 0


@pytest.mark.parametrize(
    "config_name",
    [
        "capacity_reduced.json",
        "unitary_learning_reduced.json",
        "metric_learning_merlin_reduced.json",
        "metric_learning_raw_features.json",
    ],
)
def test_train_and_evaluate_writes_contract_artifacts(tmp_path, config_name):
    from common import PROJECT_DIR
    from multiphoton_qml_scaling.lib import runner as paper_runner

    cfg = deep_update(
        load_runtime_ready_config(), load_config(PROJECT_DIR / "configs" / config_name)
    )
    cfg["logging"] = {"level": "info"}
    run_dir = tmp_path / "run"
    try:
        paper_runner.train_and_evaluate(cfg, run_dir)
    except FileNotFoundError:
        if config_name.startswith("metric_learning"):
            pytest.skip("vowel dataset not available")
        raise

    status = json.loads((run_dir / "run_status.json").read_text())
    assert status["status"] == "COMPLETED"
    for name in ("run.log", "config_snapshot.json", "metrics.json"):
        assert (run_dir / name).exists()
    metrics = json.loads((run_dir / "metrics.json").read_text())
    if config_name.startswith("capacity"):
        assert metrics["all_plateaus_match_eq6"] is True
