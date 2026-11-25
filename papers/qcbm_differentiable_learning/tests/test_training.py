"""Optimizer, baseline and runner checks on tiny problems."""

from __future__ import annotations

import copy
import json
import logging

import numpy as np
import pytest
from common import load_runtime_ready_config
from qcbm_differentiable_learning.lib.baselines import (
    ExactRBM,
    independent_marginal_distribution,
    uniform_distribution,
)
from qcbm_differentiable_learning.lib.data import bars_and_stripes_distribution
from qcbm_differentiable_learning.lib.mmd import MixtureOfGaussiansMMD
from qcbm_differentiable_learning.lib.objective import QcbmObjective
from qcbm_differentiable_learning.lib.optimizers import run_optimizer
from qcbm_differentiable_learning.lib.qcbm import QcbmCircuit
from qcbm_differentiable_learning.lib.runner import train_and_evaluate


def _objective(measurement_batch_size, seed=0):
    target = bars_and_stripes_distribution(2, 2)
    circuit = QcbmCircuit(4, 2, [(0, 1), (1, 3), (3, 2)])
    mmd = MixtureOfGaussiansMMD(4, [0.5, 1.0, 2.0], "hamming", "mean")
    objective = QcbmObjective(
        circuit, mmd, target, measurement_batch_size, np.random.default_rng(seed)
    )
    theta0 = np.random.default_rng(3).uniform(0, 2 * np.pi, circuit.num_parameters)
    return objective, theta0


def _train(name, steps, measurement_batch_size, **extra):
    objective, theta0 = _objective(measurement_batch_size)
    training_cfg = copy.deepcopy(load_runtime_ready_config()["training"])
    training_cfg.update(optimizer=name, max_steps=steps, **extra)
    history = []
    theta = run_optimizer(
        objective,
        theta0,
        training_cfg,
        lambda step, record: history.append(record),
        seed=0,
        rng=np.random.default_rng(1),
    )
    return objective, theta0, theta, history


def test_adam_exact_reduces_loss():
    objective, theta0, theta, history = _train("adam", 40, 0, learning_rate=0.1)
    assert len(history) == 40
    assert objective.exact_loss(theta) < 0.5 * objective.exact_loss(theta0)


def test_adam_sampled_counts_parameter_shift_measurements():
    _, theta0, _, history = _train("adam", 3, 500, learning_rate=0.1)
    assert (
        history[-1]["measurements"] == 3 * (2 * len(theta0) + 1) * 500
    )  # paper footnote 66


def test_lbfgsb_reduces_loss_and_rejects_noise():
    objective, theta0, theta, history = _train("lbfgsb", 30, 0)
    assert objective.exact_loss(theta) < objective.exact_loss(theta0)
    with pytest.raises(ValueError):
        _train("lbfgsb", 2, 100)


def test_cmaes_counts_population_measurements():
    objective, theta0, theta, history = _train(
        "cmaes", 4, 200, cmaes={"population_size": 8, "initial_sigma": 0.3}
    )
    assert history[-1]["measurements"] == 4 * 8 * 200
    again = _train("cmaes", 4, 200, cmaes={"population_size": 8, "initial_sigma": 0.3})[
        2
    ]
    np.testing.assert_allclose(
        theta, again
    )  # seeded: CMA-ES and measurement noise are reproducible


def test_spsa_runs_with_two_evaluations_per_step():
    _, _, _, history = _train("spsa", 5, 300, learning_rate=0.2)
    assert history[-1]["measurements"] == 5 * 2 * 300


def test_baselines_and_rbm_parameter_count():
    assert (
        ExactRBM(
            9, 27, 0.01, __import__("torch").Generator().manual_seed(0)
        ).num_parameters
        == 279
    )  # equals the depth-10 QCBM
    assert (
        ExactRBM(
            10, 27, 0.01, __import__("torch").Generator().manual_seed(0)
        ).num_parameters
        == 307
    )
    target = bars_and_stripes_distribution(3, 3)
    marginal = independent_marginal_distribution(target, 9)
    assert marginal.sum() == pytest.approx(1.0)
    assert (
        marginal[target > 0].sum() < 1.0
    )  # a product distribution leaks mass onto invalid patterns
    assert uniform_distribution(3).sum() == pytest.approx(1.0)


def test_runner_end_to_end_writes_evidence(tmp_path):
    cfg = load_runtime_ready_config()
    cfg["training"]["max_steps"] = 3
    cfg["model"]["depth"] = 2
    run_dir = tmp_path / "run_test"
    train_and_evaluate(cfg, run_dir)
    for name in (
        "run.log",
        "run_status.json",
        "config_snapshot.json",
        "metrics.json",
        "losses.csv",
        "structure.json",
    ):
        assert (run_dir / name).exists(), name
    status = json.loads((run_dir / "run_status.json").read_text())
    assert status["status"] == "COMPLETED" and status["seed"] == cfg["seed"]
    metrics = json.loads((run_dir / "metrics.json").read_text())
    assert 0.0 <= metrics["final"]["valid_rate"] <= 1.0
    logging.shutdown()


def test_runner_records_failure(tmp_path):
    cfg = load_runtime_ready_config()
    cfg["model"]["entangler"] = "not_a_layout"
    run_dir = tmp_path / "run_fail"
    with pytest.raises(ValueError):
        train_and_evaluate(cfg, run_dir)
    status = json.loads((run_dir / "run_status.json").read_text())
    assert status["status"] == "FAILED" and status["error"]["type"] == "ValueError"


def test_rbm_beta1_and_wall_clock_reach_the_baseline(tmp_path):
    cfg = load_runtime_ready_config()
    cfg["experiment"]["type"] = "train_baseline"
    cfg["baseline"].update(
        type="rbm", hidden_units=4, learning_rate=0.05, beta1=0.0, steps=3
    )
    cfg["dataset"].update(rows=2, cols=2)
    run_dir = tmp_path / "run_rbm"
    train_and_evaluate(cfg, run_dir)
    metrics = json.loads((run_dir / "metrics.json").read_text())
    assert metrics["num_parameters"] == 4 * 4 + 4 + 4
    assert metrics["training_wall_clock_seconds"] > 0
    logging.shutdown()


def test_rbm_beta1_changes_training():
    target = bars_and_stripes_distribution(2, 2)
    outputs = []
    for beta1 in (0.0, 0.9):
        cfg = {
            "hidden_units": 4,
            "init_std": 0.01,
            "learning_rate": 0.05,
            "steps": 20,
            "beta1": beta1,
        }
        from qcbm_differentiable_learning.lib.baselines import train_rbm

        outputs.append(train_rbm(target, 4, cfg, 0, lambda step, record: None))
    assert not np.allclose(outputs[0], outputs[1])
