"""MerLin dual-rail photonic Born machine: shapes, mapping, gradients, runner integration."""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch
from common import load_runtime_ready_config
from qcbm_differentiable_learning.lib.data import bars_and_stripes_distribution
from qcbm_differentiable_learning.lib.mmd import MixtureOfGaussiansMMD
from qcbm_differentiable_learning.lib.objective import QcbmObjective
from qcbm_differentiable_learning.lib.photonic_qcbm import DualRailPhotonicCircuit
from qcbm_differentiable_learning.lib.runner import train_and_evaluate


def _random_theta(circuit, seed=0):
    return circuit.initial_parameters(np.random.default_rng(seed), "uniform_0_2pi")


def test_shapes_normalisation_and_parameter_count():
    circuit = DualRailPhotonicCircuit(3, 1)
    probabilities = circuit.probabilities(torch.as_tensor(_random_theta(circuit))[None])
    assert probabilities.shape == (1, 8) and probabilities.dtype == torch.float64
    assert float(probabilities.sum()) == pytest.approx(1.0)
    # 2n modes: a universal interferometer has (2n)^2 = 36 real phases minus the layer's own
    # bookkeeping; the paper-scale circuit has 306 parameters for 9 pairs.
    assert DualRailPhotonicCircuit(9, 1).num_parameters == 306
    assert circuit.depth == 1 and DualRailPhotonicCircuit(3, 2).num_parameters == 2 * 30


def test_computation_space_is_dual_rail_with_postselection():
    circuit = DualRailPhotonicCircuit(3, 1)
    assert "DUAL_RAIL" in str(circuit.layer.computation_space).upper()
    theta = _random_theta(circuit)
    success = circuit.postselection_probability(theta)
    assert 0.0 < success < 1.0
    # The DUAL_RAIL distribution is the unbunched distribution restricted to code words.
    assert circuit.layer.output_keys[0] == (1, 0, 1, 0, 1, 0)  # bits 000, qubit 0 first


def test_mode_pair_convention_matches_bit_ordering():
    circuit = DualRailPhotonicCircuit(2, 1)
    keys = circuit.layer.output_keys
    # qubit 0 is the most significant bit; bit 1 means the photon sits in the second mode.
    assert keys == [(1, 0, 1, 0), (1, 0, 0, 1), (0, 1, 1, 0), (0, 1, 0, 1)]


def test_jacobian_gradient_equals_autograd_when_exact_and_is_unbiased_when_sampled():
    target = bars_and_stripes_distribution(2, 2)
    circuit = DualRailPhotonicCircuit(4, 1)
    mmd = MixtureOfGaussiansMMD(4, [0.5, 1.0, 2.0], "hamming", "sum")
    theta = _random_theta(circuit)
    exact = QcbmObjective(circuit, mmd, target, None, np.random.default_rng(0))
    autograd = exact.autograd_evaluation(theta).gradient
    np.testing.assert_allclose(
        exact.sampled_jacobian_evaluation(theta).gradient, autograd, atol=1e-12
    )
    sampled = QcbmObjective(circuit, mmd, target, 2000, np.random.default_rng(1))
    mean_gradient = np.mean(
        [sampled.evaluate(theta).gradient for _ in range(300)], axis=0
    )
    assert np.max(np.abs(mean_gradient - autograd)) < 0.2 * np.max(np.abs(autograd))
    assert sampled.evaluate(theta).measurements == 2000


def test_runner_trains_photonic_model_and_reports_hardware_fields(tmp_path):
    cfg = load_runtime_ready_config()
    cfg["model"].update(name="dual_rail_photonic", depth=1)
    cfg["dataset"].update(rows=2, cols=2)
    cfg["training"].update(max_steps=3, measurement_batch_size=500)
    run_dir = tmp_path / "run_photonic"
    train_and_evaluate(cfg, run_dir)
    metrics = json.loads((run_dir / "metrics.json").read_text())
    report = metrics["photonic"]
    assert report["computation_space"] == "DUAL_RAIL"
    assert report["num_photons"] == 4 and report["num_modes"] == 8
    assert 0.0 < report["postselection_probability_final"] <= 1.0
    assert metrics["training_wall_clock_seconds"] > 0 and metrics["entangler"] == "none"
    assert (run_dir / "run_status.json").exists()


def test_circuit_depends_on_parameters_and_gradient_matches_finite_difference():
    target = bars_and_stripes_distribution(2, 2)
    circuit = DualRailPhotonicCircuit(4, 1)
    mmd = MixtureOfGaussiansMMD(4, [0.5, 1.0, 2.0], "hamming", "sum")
    objective = QcbmObjective(circuit, mmd, target, None, np.random.default_rng(0))
    theta = _random_theta(circuit)
    other = _random_theta(circuit, seed=1)
    assert not np.allclose(
        objective.probabilities(theta), objective.probabilities(other)
    )
    gradient = objective.autograd_evaluation(theta).gradient
    assert np.linalg.norm(gradient) > 0
    finite_difference = objective.finite_difference_gradient(theta, 1e-5)
    np.testing.assert_allclose(gradient, finite_difference, atol=1e-8)
