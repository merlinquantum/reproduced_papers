from __future__ import annotations

import math

import common  # noqa: F401  (puts the repository root on sys.path)
import numpy as np
import torch
from quantum_kernel_alignment_sgd.lib.data import DataSplit
from quantum_kernel_alignment_sgd.lib.feature_map import CovariantFeatureMap
from quantum_kernel_alignment_sgd.lib.kernels import FidelityKernel
from quantum_kernel_alignment_sgd.lib.metrics import (
    aggregate_over_seeds,
    rolling_mean,
    theta_distance,
)
from quantum_kernel_alignment_sgd.lib.pegasos import PegasosQKA, PegasosSettings

HALF_PI = math.pi / 2


def _settings(**changes) -> PegasosSettings:
    values = {
        "regularization_c": 500.0,
        "num_steps": 5,
        "window": None,
        "initial_theta": 0.2,
        "train_theta": True,
        "spsa_learning_rate": 0.1,
        "spsa_perturbation": 0.1,
        "warm_start_size": None,
        "kernel_offset": 1.0,
        "evaluate_every": None,
    }
    values.update(changes)
    return PegasosSettings(**values)


def _model(settings: PegasosSettings) -> PegasosQKA:
    feature_map = CovariantFeatureMap(2, [[0, 1]], "cz", "cpu", torch.float64)
    kernel = FidelityKernel(feature_map, None, 1.0, None)
    return PegasosQKA(kernel, settings, np.random.default_rng(0))


def test_cold_start_first_step_stores_a_support_vector_without_moving_theta():
    model = _model(_settings())
    value, margin_violated = model.step(np.array([0.1, 0.2, 0.3, 0.4]), 1, HALF_PI)
    # No support vector yet: the decision value is 0, the margin is violated,
    # and the SPSA objective is identically 0, so theta does not move.
    assert value == 0.0
    assert margin_violated
    assert model.theta == 0.2
    assert model.kernel.evaluations["training"] == 0


def test_second_step_uses_offset_kernel_and_moves_theta():
    model = _model(_settings())
    first = np.array([0.1, 0.2, 0.3, 0.4])
    model.step(first, 1, HALF_PI)
    value, margin_violated = model.step(first, -1, HALF_PI)
    # Same sample and same theta: fidelity 1 plus offset 1, label +1.
    assert math.isclose(value, 2.0, abs_tol=1e-12)
    assert margin_violated
    assert model.theta != 0.2
    # One evaluation for the decision value and two for the SPSA step.
    assert model.kernel.evaluations["training"] == 3


def test_frozen_theta_and_window():
    model = _model(_settings(train_theta=False, window=1))
    sample = np.array([0.1, 0.2, 0.3, 0.4])
    model.step(sample, 1, HALF_PI)
    model.step(sample, -1, HALF_PI)
    assert model.theta == 0.2
    # Window 1 keeps only the most recent stored sample, whose label is -1.
    values = model.weighted_kernel_sum(sample, np.array([HALF_PI]), 0.2, "evaluation")
    assert math.isclose(values[0], -2.0, abs_tol=1e-12)
    predictions = model.predict(
        DataSplit(sample[None, :], np.array([-1])), structure=HALF_PI
    )
    assert predictions.tolist() == [-1]


def test_metric_helpers():
    assert math.isclose(
        theta_distance(HALF_PI + 2 * math.pi, HALF_PI), 0.0, abs_tol=1e-12
    )
    assert math.isclose(theta_distance(HALF_PI + math.pi, HALF_PI), math.pi)
    assert math.isclose(
        theta_distance(HALF_PI + math.pi, HALF_PI, math.pi), 0.0, abs_tol=1e-12
    )
    assert math.isclose(theta_distance(0.0, HALF_PI), HALF_PI)
    np.testing.assert_allclose(
        rolling_mean(np.array([1.0, 0.0, 1.0, 1.0]), 2), [1.0, 0.5, 0.5, 1.0]
    )
    aggregate = aggregate_over_seeds(
        [{"seed": 0, "a": 1.0, "b": None}, {"seed": 1, "a": 3.0, "b": 2}]
    )
    assert aggregate["a"] == {"mean": 2.0, "std": math.sqrt(2.0), "count": 2}
    assert aggregate["b"] == {"mean": 2.0, "std": 0.0, "count": 1}
