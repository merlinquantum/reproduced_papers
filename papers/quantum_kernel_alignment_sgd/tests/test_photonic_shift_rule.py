from __future__ import annotations

import copy
import math

import numpy as np
import pytest
import torch
from common import load_runtime_ready_config
from quantum_kernel_alignment_sgd.lib import runner as qka_runner
from quantum_kernel_alignment_sgd.lib.data import DataSplit
from quantum_kernel_alignment_sgd.lib.pegasos import PegasosQKA, PegasosSettings
from quantum_kernel_alignment_sgd.lib.photonic_kernel_merlin import (
    PhotonicCovariantFeatureMap,
    PhotonicFidelityKernel,
)
from quantum_kernel_alignment_sgd.lib.photonic_shift_rule import (
    SHIFT_RULES,
    GradientErrorSettings,
    ShiftRulePegasosQKA,
    estimate_theta_derivative,
    general_shift_rule,
    measure_gradient_error,
    shifted_kernel_entries,
)

NUM_PAIRS = 3
HALF_PI = math.pi / 2


def _kernel():
    feature_map = PhotonicCovariantFeatureMap(NUM_PAIRS, "cpu", torch.float64)
    return PhotonicFidelityKernel(feature_map, None, 1.0, None)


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


@pytest.mark.parametrize("num_photons", [1, 2, 3])
def test_general_rule_differentiates_trigonometric_polynomials(num_photons):
    rule = general_shift_rule(num_photons)
    assert len(rule.shifts) == 2 * num_photons
    rng = np.random.default_rng(num_photons)
    cosine_weights = rng.normal(size=num_photons + 1)
    sine_weights = rng.normal(size=num_photons + 1)
    orders = np.arange(num_photons + 1)

    def function(phase):
        return np.sum(
            cosine_weights * np.cos(orders * phase)
            + sine_weights * np.sin(orders * phase)
        )

    def derivative(phase):
        return np.sum(
            orders
            * (
                -cosine_weights * np.sin(orders * phase)
                + sine_weights * np.cos(orders * phase)
            )
        )

    for phase in (0.0, 0.7, -2.1):
        estimate = sum(
            coefficient * function(phase + shift)
            for shift, coefficient in zip(rule.shifts, rule.coefficients, strict=True)
        )
        assert math.isclose(estimate, derivative(phase), abs_tol=1e-12)


@pytest.mark.parametrize("rule_name", sorted(SHIFT_RULES))
def test_rules_match_a_finite_difference_of_the_kernel(rule_name):
    kernel = _kernel()
    rng = np.random.default_rng(0)
    features = rng.uniform(-math.pi, math.pi, size=(5, 2 * NUM_PAIRS))
    query_angle = 1.3
    support_angles = rng.uniform(0, 2 * math.pi, size=4)
    entries = shifted_kernel_entries(
        kernel,
        SHIFT_RULES[rule_name],
        features[0],
        query_angle,
        features[1:],
        support_angles,
    )
    assert entries.shape == (len(SHIFT_RULES[rule_name].shifts), 4, NUM_PAIRS)
    derivative = estimate_theta_derivative(SHIFT_RULES[rule_name], entries, None, None)
    step = 1e-5
    plus, minus = (
        kernel.evaluate(
            features[:1],
            np.array([query_angle + sign * step]),
            features[1:],
            support_angles,
            "evaluation",
        )[0]
        for sign in (1, -1)
    )
    np.testing.assert_allclose(derivative, (plus - minus) / (2 * step), atol=1e-8)


def test_shot_sampling_requires_a_generator_and_is_unbiased():
    rule = SHIFT_RULES["photonic_shift_reduced"]
    entries = np.full((2, 1, NUM_PAIRS), 0.5)
    entries[0] = 0.75
    with pytest.raises(ValueError, match="shot generator"):
        estimate_theta_derivative(rule, entries, 10, None)
    repeated = np.broadcast_to(entries, (20000, *entries.shape))
    estimates = estimate_theta_derivative(rule, repeated, 16, np.random.default_rng(0))
    exact = estimate_theta_derivative(rule, entries, None, None)
    assert abs(estimates.mean() - exact[0]) < 0.01


def test_shift_rule_step_moves_theta_like_exact_gradient_descent():
    kernel = _kernel()
    rule = SHIFT_RULES["photonic_shift_general"]
    model = ShiftRulePegasosQKA(
        kernel, _settings(), np.random.default_rng(0), rule, None, None
    )
    rng = np.random.default_rng(1)
    first, second = rng.uniform(-1, 1, size=(2, 2 * NUM_PAIRS))
    model.step(first, 1, HALF_PI)
    # No support vector before the first step: theta does not move.
    assert model.theta == 0.2
    assert kernel.evaluations["training"] == 0
    value, margin_violated = model.step(second, -1, HALF_PI)
    assert margin_violated
    # One value circuit, then 4 shifts on each pair for the one support vector.
    assert kernel.evaluations["training"] == 1 + 4 * NUM_PAIRS

    factor = -1 * 500.0 / 3
    step = 1e-5
    plus, minus = (
        kernel.evaluate(
            second[None],
            np.array([0.2 + sign * step]),
            first[None],
            np.array([0.2]),
            "evaluation",
        )[0, 0]
        for sign in (1, -1)
    )
    expected = 0.2 - 0.1 * (-factor * (plus - minus) / (2 * step))
    assert math.isclose(model.theta, expected, abs_tol=1e-6)


def test_gradient_error_decreases_with_shots_and_rules_agree():
    kernel = _kernel()
    rng = np.random.default_rng(0)
    split = DataSplit(
        rng.uniform(-math.pi, math.pi, size=(12, 2 * NUM_PAIRS)), np.ones(12, dtype=int)
    )
    settings = GradientErrorSettings(
        num_entries=20,
        repetitions=50,
        total_shots=[240, 24000],
        finite_difference_half_widths=[0.1],
        max_misalignment=0.6,
    )
    result = measure_gradient_error(kernel, split, settings, np.random.default_rng(1))
    assert result["max_rule_disagreement"] < 1e-10
    assert result["shots_per_circuit_photonic_shift_general_shots_240"] == 20
    assert result["shots_per_circuit_finite_difference_0.1_shots_240"] == 120
    for estimator in (*SHIFT_RULES, "finite_difference_0.1"):
        assert (
            result[f"rms_error_{estimator}_shots_24000"]
            < result[f"rms_error_{estimator}_shots_240"]
        )
    with pytest.raises(ValueError, match="fewer than the circuits"):
        measure_gradient_error(
            kernel,
            split,
            GradientErrorSettings(20, 50, [5], [0.1], 0.6),
            np.random.default_rng(1),
        )


def test_runner_selects_and_validates_the_estimator():
    cfg = load_runtime_ready_config()
    kernel = _kernel()
    rng = np.random.default_rng(0)
    assert type(qka_runner._build_pegasos_model(cfg, kernel, rng, rng)) is PegasosQKA

    with_shots = copy.deepcopy(cfg)
    with_shots["theta_gradient"]["shots_per_circuit"] = 10
    with pytest.raises(ValueError, match="must be null"):
        qka_runner._build_pegasos_model(with_shots, kernel, rng, rng)

    shift_on_qubits = copy.deepcopy(cfg)
    shift_on_qubits["theta_gradient"]["estimator"] = "photonic_shift_general"
    with pytest.raises(ValueError, match="covariant_photonic_merlin"):
        qka_runner._build_pegasos_model(shift_on_qubits, kernel, rng, rng)

    photonic = copy.deepcopy(shift_on_qubits)
    photonic["feature_map"]["kind"] = "covariant_photonic_merlin"
    model = qka_runner._build_pegasos_model(photonic, kernel, rng, rng)
    assert isinstance(model, ShiftRulePegasosQKA)

    unknown = copy.deepcopy(cfg)
    unknown["theta_gradient"]["estimator"] = "autograd"
    with pytest.raises(ValueError, match="Unknown theta_gradient.estimator"):
        qka_runner._build_pegasos_model(unknown, kernel, rng, rng)
