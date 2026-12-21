from __future__ import annotations

import json

import pytest
from common import PROJECT_DIR, build_project_cli_parser, load_runtime_ready_config
from learning_beyond_mnls.lib.runner import EXPERIMENTS


def test_project_folder_is_learning_beyond_mnls():
    assert PROJECT_DIR.name == "learning_beyond_mnls"


def test_cli_help_exits_cleanly():
    parser, _ = build_project_cli_parser()
    with pytest.raises(SystemExit) as exc:
        parser.parse_args(["--help"])
    assert exc.value.code == 0


def test_cli_parses_experiment_flag():
    parser, _ = build_project_cli_parser()
    args = parser.parse_args(["--experiment", "e8_discrete_log"])
    assert args.experiment == "e8_discrete_log"


def test_defaults_run_end_to_end(tmp_path):
    from learning_beyond_mnls.lib import runner as paper_runner

    cfg = load_runtime_ready_config()
    run_dir = tmp_path / "run"
    paper_runner.train_and_evaluate(cfg, run_dir)

    status = json.loads((run_dir / "run_status.json").read_text())
    assert status["status"] == "COMPLETED"
    metrics = json.loads((run_dir / "metrics.json").read_text())
    assert (
        metrics["experiment"] == cfg["experiment"]["name"] == "e3_kernel_concentration"
    )
    assert (run_dir / "records.json").exists()


def test_every_config_names_a_known_experiment_with_params():
    for path in sorted((PROJECT_DIR / "configs").glob("*.json")):
        cfg = json.loads(path.read_text())
        assert cfg.get("description"), path.name
        if path.name == "defaults.json" or "experiment" in cfg:
            name = cfg["experiment"]["name"]
            assert name in EXPERIMENTS, path.name
            assert name in cfg["params"], path.name
