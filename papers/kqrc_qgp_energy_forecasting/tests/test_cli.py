from __future__ import annotations

import json

import pytest
from common import PROJECT_DIR, build_project_cli_parser


def test_project_folder_is_kqrc_qgp_energy_forecasting():
    assert PROJECT_DIR.name == "kqrc_qgp_energy_forecasting"


def test_cli_help_exits_cleanly():
    parser, _ = build_project_cli_parser()
    with pytest.raises(SystemExit) as exc:
        parser.parse_args(["--help"])
    assert exc.value.code == 0


@pytest.mark.parametrize(
    "experiment",
    [
        "kqrc_benchmark",
        "kqrc_scaling",
        "pkqrc_scaling",
        "qgp_groups",
        "qgp_utility",
        "kernel_diagnostics",
    ],
)
def test_cli_parses_experiment_flag(experiment):
    parser, _ = build_project_cli_parser()
    assert parser.parse_args(["--experiment", experiment]).experiment == experiment


def test_every_config_names_a_known_experiment():
    from kqrc_qgp_energy_forecasting.lib.experiments import EXPERIMENTS

    for path in (PROJECT_DIR / "configs").glob("*.json"):
        cfg = json.loads(path.read_text())
        name = cfg["experiment"]["name"]
        assert name in EXPERIMENTS, path.name
        if path.name != "defaults.json":
            assert name in cfg["params"], path.name
