from __future__ import annotations

import json
from copy import deepcopy

import pytest
from common import PROJECT_DIR, build_project_cli_parser, load_runtime_ready_config

from runtime_lib.config import deep_update, load_config
from runtime_lib.dtypes import resolve_config_dtypes


def test_cli_help_exits_cleanly():
    parser, _ = build_project_cli_parser()
    with pytest.raises(SystemExit) as exc:
        parser.parse_args(["--help"])
    assert exc.value.code == 0


def test_cli_exposes_experiment_and_instance_seed_flags():
    parser, _ = build_project_cli_parser()
    args = parser.parse_args(["--experiment", "gurvits", "--instance-seeds", "1,2"])
    assert args.experiment == "gurvits"
    assert args.instance_seeds == [1, 2]


def _run(cfg, tmp_path):
    from adaptive_linear_optics_qml.lib import runner as paper_runner

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "config_snapshot.json").write_text(
        json.dumps({"stub": True}), encoding="utf-8"
    )
    paper_runner.train_and_evaluate(cfg, run_dir)
    return run_dir


def test_defaults_run_writes_contract_artifacts(tmp_path):
    run_dir = _run(load_runtime_ready_config(), tmp_path)
    status = json.loads((run_dir / "run_status.json").read_text())
    metrics = json.loads((run_dir / "metrics.json").read_text())
    assert status["status"] == "COMPLETED"
    assert metrics["experiment"] == "identities"
    assert metrics["summary"]["all_passed"] is True
    log = (run_dir / "run.log").read_text()
    assert log.count("RUN_STARTED") == 1 and log.count("RUN_COMPLETED") == 1


TINY_OVERRIDES = {
    "scaling_probability": {
        "scaling_probability": {
            "m": 6,
            "n": 3,
            "k_values": [1, 2],
            "r_values": [0, 1, 2],
            "timing_repeats": 1,
            "max_timed_terms": 100,
        },
    },
    "scaling_overlap": {
        "scaling_overlap": {
            "timing_repeats": 1,
            "max_timed_terms": 1000,
            "photon_sweep": {"n_values": [2, 3], "mode_factor": 2, "k": 1},
            "adaptive_sweep": {"m": 6, "n": 3, "r": 1, "k_values": [1, 2]},
        },
    },
    "adaptive_outcomes": {
        "instances": {"grid": [[4, 2, 1], [4, 2, 2]], "seeds": [0]},
        "adaptive_outcomes": {"analytic_modes": [16]},
    },
    "algorithm1_shots": {
        "instances": {"grid": [[4, 2, 1], [4, 2, 2]], "seeds": [0]},
        "algorithm1_shots": {"shots": [10, 100], "repeats": 2},
    },
    "gurvits": {
        "gurvits": {"m": 6, "sizes": [2, 3], "samples": [10, 100], "repeats": 2},
    },
    "svm_theory": {
        "instances": {"grid": [[4, 2, 1]], "seeds": [0], "family": "full_prefix"},
        "svm_theory": {
            "tolerance": 1e-10,
            "points": 3,
            "outcomes_per_device": 2,
            "shots": 100,
            "detected": 1,
        },
    },
    "merlin_crosscheck": {
        "instances": {
            "grid": [[4, 2, 1], [5, 2, 2]],
            "seeds": [0],
            "family": "last_outcome",
        },
        "merlin_crosscheck": {"tolerance": 1e-10},
    },
}


@pytest.mark.parametrize("experiment", sorted(TINY_OVERRIDES))
def test_every_experiment_runs_on_a_tiny_config(experiment, tmp_path):
    cfg = deep_update(
        deepcopy(load_config(PROJECT_DIR / "configs" / "defaults.json")),
        TINY_OVERRIDES[experiment],
    )
    cfg["experiment"] = experiment
    run_dir = _run(resolve_config_dtypes(cfg), tmp_path)
    assert (
        json.loads((run_dir / "run_status.json").read_text())["status"] == "COMPLETED"
    )
    assert json.loads((run_dir / "metrics.json").read_text())["records"]


@pytest.mark.parametrize(
    "config_name",
    [
        "identities",
        "scaling_probability",
        "scaling_overlap",
        "adaptive_outcomes",
        "algorithm1_shots",
        "gurvits",
        "svm_theory",
    ],
)
def test_named_configs_name_their_experiment(config_name):
    overlay = load_config(PROJECT_DIR / "configs" / f"{config_name}.json")
    assert overlay["experiment"] == config_name
    assert config_name in overlay


def test_merlin_config_names_its_experiment_and_family():
    overlay = load_config(PROJECT_DIR / "configs" / "merlin_crosscheck_merlin.json")
    assert overlay["experiment"] == "merlin_crosscheck"
    assert overlay["instances"]["family"] == "last_outcome"
    assert all(n <= m - k for m, n, k in overlay["instances"]["grid"])
    assert all(n >= 2 for _, n, _ in overlay["instances"]["grid"])


def test_merlin_crosscheck_rejects_full_prefix_family(tmp_path):
    cfg = deep_update(
        deepcopy(load_config(PROJECT_DIR / "configs" / "defaults.json")),
        TINY_OVERRIDES["merlin_crosscheck"],
    )
    cfg["experiment"] = "merlin_crosscheck"
    cfg["instances"]["family"] = "full_prefix"
    with pytest.raises(ValueError, match="last_outcome"):
        _run(resolve_config_dtypes(cfg), tmp_path)


def test_unknown_experiment_fails_clearly(tmp_path):
    from adaptive_linear_optics_qml.lib import runner as paper_runner

    cfg = load_runtime_ready_config()
    cfg["experiment"] = "not_an_experiment"
    with pytest.raises(ValueError, match="Unknown experiment"):
        paper_runner.train_and_evaluate(cfg, tmp_path)


def test_unsupported_device_fails_clearly(tmp_path):
    from adaptive_linear_optics_qml.lib import runner as paper_runner

    cfg = load_runtime_ready_config()
    cfg["device"] = "cuda"
    with pytest.raises(ValueError, match="device"):
        paper_runner.train_and_evaluate(cfg, tmp_path)
