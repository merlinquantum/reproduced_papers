from __future__ import annotations

import json
from copy import deepcopy

import pytest
from common import (
    PROJECT_DIR,
    REPO_ROOT,
    build_project_cli_parser,
    load_runtime_ready_config,
    requires_mnist,
)

from runtime_lib.config import deep_update, load_config
from runtime_lib.dtypes import resolve_config_dtypes


def test_cli_help_exits_cleanly():
    parser, _ = build_project_cli_parser()
    with pytest.raises(SystemExit) as exc:
        parser.parse_args(["--help"])
    assert exc.value.code == 0


def _overlay(name: str) -> dict:
    cfg = deep_update(
        deepcopy(load_runtime_ready_config()),
        load_config(PROJECT_DIR / "configs" / name),
    )
    cfg["data_root"] = str(REPO_ROOT / "data")
    return resolve_config_dtypes(cfg)


@pytest.mark.parametrize(
    "config_name, expected_files",
    [
        ("defaults.json", ["product_adversary.npz"]),
        ("e7_loe_reduced.json", ["loe_vs_depth.npz"]),
        ("e8_approx_attack_reduced.json", ["approximate_universal_attack.npz"]),
        pytest.param("e10_mnist_reduced.json", [], marks=requires_mnist),
    ],
)
def test_train_and_evaluate_writes_contract_artifacts(
    tmp_path, config_name, expected_files
):
    from adversarial_robustness_guarantees.lib import runner as paper_runner

    cfg = _overlay(config_name)
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    paper_runner.train_and_evaluate(cfg, run_dir)

    status = json.loads((run_dir / "run_status.json").read_text())
    assert status["status"] == "COMPLETED"
    metrics = json.loads((run_dir / "metrics.json").read_text())
    assert metrics["artifacts"] == expected_files
    for name in expected_files:
        assert (run_dir / name).exists()
    log = (run_dir / "run.log").read_text()
    assert log.count("RUN_STARTED") == 1 and log.count("RUN_COMPLETED") == 1


def test_unknown_experiment_fails_clearly(tmp_path):
    from adversarial_robustness_guarantees.lib import runner as paper_runner

    cfg = _overlay("defaults.json")
    cfg["experiment"]["name"] = "E99_missing"
    with pytest.raises(ValueError, match="Unknown experiment"):
        paper_runner.train_and_evaluate(cfg, tmp_path)
