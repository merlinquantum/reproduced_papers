from __future__ import annotations

import json

import pytest
from common import PROJECT_DIR, build_project_cli_parser, load_runtime_ready_config
from cost_function_barren_plateaus.lib.experiments import EXPERIMENTS


def test_cli_help_exits_cleanly():
    parser, _ = build_project_cli_parser()
    with pytest.raises(SystemExit) as exc:
        parser.parse_args(["--help"])
    assert exc.value.code == 0


def test_cli_parses_paper_flags():
    parser, _ = build_project_cli_parser()
    args = parser.parse_args(
        [
            "--experiment",
            "autoencoder_training",
            "--n-b",
            "20",
            "--layers",
            "3",
            "--cost",
            "global",
            "--max-iterations",
            "7",
            "--inner-solver",
            "powell",
            "--plot",
            "true",
        ]
    )
    assert (
        args.experiment,
        args.n_b,
        args.layers,
        args.cost,
        args.max_iterations,
        args.inner_solver,
        args.plot,
    ) == ("autoencoder_training", 20, 3, "global", 7, "powell", True)


def test_cli_rejects_unknown_cost():
    parser, _ = build_project_cli_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["--cost", "hybrid"])


def test_defaults_are_float64_cpu():
    cfg = load_runtime_ready_config()
    assert cfg["dtype"].label == "float64"
    assert cfg["device"] == "cpu"


@pytest.mark.parametrize(
    "config_path", sorted((PROJECT_DIR / "configs").glob("*.json"))
)
def test_named_configs_parse_and_name_an_experiment(config_path):
    config = json.loads(config_path.read_text())
    assert "description" in config
    if config_path.name != "defaults.json":
        assert config["experiment"] in EXPERIMENTS


def test_cli_experiment_choices_match_the_registry():
    schema = json.loads((PROJECT_DIR / "cli.json").read_text())
    (experiment_flag,) = [
        a for a in schema["arguments"] if a["flags"] == ["--experiment"]
    ]
    assert set(experiment_flag["choices"]) == set(EXPERIMENTS)


@pytest.mark.parametrize(
    "sweep_path", sorted((PROJECT_DIR / "configs" / "sweeps").glob("*.json"))
)
def test_sweep_specs_reference_existing_base_configs(sweep_path):
    spec = json.loads(sweep_path.read_text())
    assert (PROJECT_DIR / spec["base_config"]).exists()
    assert spec["seeds"] and spec["grid"]
