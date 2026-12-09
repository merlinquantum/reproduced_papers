from __future__ import annotations

import json

import pytest
from common import PROJECT_DIR, build_project_cli_parser, load_runtime_ready_config


def test_project_is_qiml_spatiotemporal_chaos():
    assert PROJECT_DIR.name == "QIML_spatiotemporal_chaos"


def test_cli_help_exits_cleanly():
    parser, _ = build_project_cli_parser()
    with pytest.raises(SystemExit) as exc:
        parser.parse_args(["--help"])
    assert exc.value.code == 0


def test_cli_flags_map_to_config_paths():
    parser, _ = build_project_cli_parser()
    args = parser.parse_args(
        [
            "--prior-kind",
            "empirical",
            "--prior-variant",
            "fixed",
            "--detach-prior-input",
            "true",
        ]
    )
    assert args.prior_kind == "empirical"
    assert args.prior_variant == "fixed"
    assert args.detach_prior_input is True


def test_train_and_evaluate_tiny_run_writes_contract_artifacts(tmp_path):
    from lib import data as ks_data
    from lib import runner

    cfg = load_runtime_ready_config()
    try:
        ks_data.resolve_ks_path(cfg)
    except FileNotFoundError:
        pytest.skip("KS data not downloaded")
    cfg["training"]["epochs"] = 1
    cfg["prior"]["fit_epochs"] = 5
    cfg["evaluation"]["horizon"] = 20
    cfg["evaluation"]["mse_first_steps"] = 10
    cfg["evaluation"]["autocorr_max_lag"] = 10
    run_dir = tmp_path / "run"
    run_dir.mkdir()

    metrics = runner.train_and_evaluate(cfg, run_dir)

    status = json.loads((run_dir / "run_status.json").read_text())
    assert status["status"] == "COMPLETED"
    assert (run_dir / "metrics.json").exists()
    assert (run_dir / "prior.npy").exists()
    assert metrics["evaluation"]["test"]["n_trajectories"] >= 1
    assert (
        metrics["prior"]["trainable_params"]
        == 3 * cfg["prior"]["n_qubits"] * cfg["prior"]["n_layers"]
    )
