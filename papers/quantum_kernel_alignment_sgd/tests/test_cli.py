from __future__ import annotations

import json

import numpy as np
import pytest
from common import PROJECT_DIR, build_project_cli_parser, load_runtime_ready_config
from quantum_kernel_alignment_sgd.lib import runner as qka_runner


def test_cli_help_exits_cleanly():
    parser, _ = build_project_cli_parser()
    with pytest.raises(SystemExit) as exc:
        parser.parse_args(["--help"])
    assert exc.value.code == 0


def _run(tmp_path, name, **changes):
    cfg = load_runtime_ready_config()
    for section, values in changes.items():
        if isinstance(values, dict) and isinstance(cfg[section], dict):
            cfg[section].update(values)
        else:
            cfg[section] = values
    run_dir = tmp_path / name
    run_dir.mkdir()
    qka_runner.train_and_evaluate(cfg, run_dir)
    status = json.loads((run_dir / "run_status.json").read_text())
    metrics = json.loads((run_dir / "metrics.json").read_text())
    assert status["status"] == "COMPLETED"
    assert status["metrics_path"] == "metrics.json"
    return run_dir, metrics


def test_pegasos_run_writes_artifacts_and_is_deterministic(tmp_path):
    changes = {"pegasos": {"num_steps": 12, "evaluate_every": 4}}
    run_dir, metrics = _run(tmp_path, "first", **changes)
    for artifact in ("run.log", "config_snapshot.json", "trajectories.npz"):
        assert (run_dir / artifact).exists()
    per_seed = metrics["variants"]["reported"]["per_seed"][0]
    assert per_seed["seed"] == 42
    assert 0.0 <= per_seed["final_test_accuracy"] <= 1.0
    assert per_seed["training_kernel_evaluations"] > 0

    second_dir, _ = _run(tmp_path, "second", **changes)
    with np.load(run_dir / "trajectories.npz") as first:
        with np.load(second_dir / "trajectories.npz") as second:
            theta_key = "reported/seed_42/theta"
            assert first[theta_key].shape == (12,)
            np.testing.assert_array_equal(first[theta_key], second[theta_key])
            assert first["reported/seed_42/evaluation_steps"].tolist() == [4, 8, 12]


def test_held_out_rows_can_follow_the_drift(tmp_path):
    drift = {"initial_structure": 0.0, "period": 40}
    pegasos = {"num_steps": 20, "evaluate_every": 5}
    fixed_dir, _ = _run(tmp_path, "fixed", dataset={"drift": drift}, pegasos=pegasos)
    current_dir, metrics = _run(
        tmp_path,
        "current",
        dataset={"drift": drift, "evaluation_structure": None},
        pegasos=pegasos,
    )
    per_seed = metrics["variants"]["reported"]["per_seed"][0]
    assert per_seed["min_test_accuracy"] <= per_seed["mean_test_accuracy"]
    with np.load(fixed_dir / "trajectories.npz") as fixed:
        with np.load(current_dir / "trajectories.npz") as current:
            # Scoring held-out rows never changes training.
            np.testing.assert_array_equal(
                fixed["reported/seed_42/theta"], current["reported/seed_42/theta"]
            )
            # The held-out rows are embedded with a different structure value,
            # so the two evaluations cannot coincide at every checkpoint.
            assert not np.array_equal(
                fixed["reported/seed_42/test_accuracy"],
                current["reported/seed_42/test_accuracy"],
            )


def test_dual_alignment_run_selects_a_variant(tmp_path):
    _, metrics = _run(
        tmp_path,
        "dual",
        experiment={
            "method": "dual_qka",
            "evaluation_splits": ["test", "validation"],
        },
        dual_alignment={"num_iterations": 3, "evaluate_every": 3},
        variants=[
            {"name": "c1", "overrides": {"dual_alignment": {"regularization_c": 1.0}}},
            {"name": "c500", "overrides": {}},
        ],
        selection={
            "metric": "final_validation_accuracy",
            "direction": "maximize",
            "split": "validation",
        },
    )
    assert metrics["selected_variant"] in ("c1", "c500")
    per_seed = metrics["variants"]["c500"]["per_seed"][0]
    # Three iterations of two 25-row matrices plus one scored model.
    assert per_seed["training_kernel_evaluations"] == 7 * 300


def test_rbf_baseline_run(tmp_path):
    run_dir, metrics = _run(tmp_path, "rbf", experiment={"method": "rbf_svm"})
    per_seed = metrics["variants"]["reported"]["per_seed"][0]
    assert 0.0 <= per_seed["final_test_accuracy"] <= 1.0
    assert not (run_dir / "trajectories.npz").exists()


def test_failed_run_records_status(tmp_path):
    cfg = load_runtime_ready_config()
    cfg["experiment"]["method"] = "unknown"
    run_dir = tmp_path / "failed"
    run_dir.mkdir()
    with pytest.raises(ValueError):
        qka_runner.train_and_evaluate(cfg, run_dir)
    status = json.loads((run_dir / "run_status.json").read_text())
    assert status["status"] == "FAILED"
    assert status["error"]["type"] == "ValueError"


def test_named_configs_reference_known_sections():
    defaults = json.loads((PROJECT_DIR / "configs" / "defaults.json").read_text())
    for path in sorted((PROJECT_DIR / "configs").glob("*.json")):
        config = json.loads(path.read_text())
        assert set(config) <= set(defaults), path.name
        names = [variant["name"] for variant in config["variants"]]
        assert len(names) == len(set(names)), path.name
        for variant in config["variants"]:
            assert set(variant["overrides"]) <= set(defaults), path.name
