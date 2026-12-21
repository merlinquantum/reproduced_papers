"""Tests of the sampling estimators (E6, E7)."""

from __future__ import annotations

import numpy as np
from adaptive_linear_optics_qml.lib.adaptive import AdaptiveInterferometer
from adaptive_linear_optics_qml.lib.estimators import (
    algorithm1_expectation,
    algorithm1_success_probabilities,
    gurvits_permanent_estimate,
    run_algorithm1,
)
from adaptive_linear_optics_qml.lib.permanents import permanent


def test_ryser_permanent_small_cases():
    assert permanent(np.zeros((0, 0))) == 1.0
    matrix = np.array([[1.0, 2.0], [3.0, 4.0]])
    assert abs(permanent(matrix) - 10.0) < 1e-12


def test_gurvits_is_unbiased_on_2x2():
    matrix = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=complex)
    rng = np.random.default_rng(0)
    estimate = gurvits_permanent_estimate(matrix, 200_000, rng)
    # Each sample is bounded by ||A||^2 < 30, so this tolerance is about 5 sigma.
    assert abs(estimate - 10.0) < 0.35


def test_algorithm1_success_probabilities_are_valid():
    device = AdaptiveInterferometer(5, 3, 1, seed=2)
    exact = algorithm1_success_probabilities(device, device, (1,), (1,))
    assert exact["same_outcome"] is True
    for key in (
        "prob_p",
        "prob_q",
        "success_given_p",
        "success_given_q",
        "normalised_overlap",
    ):
        assert 0.0 <= exact[key] <= 1.0 + 1e-12
    # Same outcome: the overlap of a state with itself is 1.
    assert abs(exact["normalised_overlap"] - 1.0) < 1e-12


def test_run_algorithm1_counts_post_selected_runs():
    exact = {
        "prob_p": 0.2,
        "prob_q": 0.3,
        "success_given_p": 0.5,
        "success_given_q": 0.25,
        "normalised_overlap": 0.4,
        "symmetric": True,
        "same_outcome": False,
    }
    result = run_algorithm1(exact, 1000, np.random.default_rng(1))
    assert result.post_selected_runs == 1000
    assert result.total_runs >= 1000
    assert 0.0 <= result.estimate <= 1.0


def test_algorithm1_estimate_converges_to_its_expectation():
    device_u = AdaptiveInterferometer(5, 3, 2, seed=5)
    device_v = AdaptiveInterferometer(5, 3, 2, seed=6)
    exact = algorithm1_success_probabilities(device_u, device_v, (1, 0), (0, 1))
    estimate = run_algorithm1(exact, 200_000, np.random.default_rng(3)).estimate
    assert abs(estimate - algorithm1_expectation(exact)) < 0.01
