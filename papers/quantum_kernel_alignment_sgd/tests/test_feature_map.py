from __future__ import annotations

import math
from functools import reduce

import common  # noqa: F401  (puts the repository root on sys.path)
import numpy as np
import pytest
import torch
from quantum_kernel_alignment_sgd.lib.feature_map import CovariantFeatureMap
from quantum_kernel_alignment_sgd.lib.kernels import FidelityKernel, ry_angles

ENTANGLER_MAP = [[0, 1], [1, 2]]
PROJECTORS = (np.diag([1.0, 0.0]), np.diag([0.0, 1.0]))
PAULI_X = np.array([[0.0, 1.0], [1.0, 0.0]])
PAULI_Z = np.diag([1.0, -1.0])


def _embed(operators: dict[int, np.ndarray], num_qubits: int) -> np.ndarray:
    """Tensor product with qubit 0 as the most significant factor."""
    factors = [operators.get(qubit, np.eye(2)) for qubit in range(num_qubits)]
    return reduce(np.kron, factors)


def _controlled(first, second, target_operator, num_qubits):
    return _embed({first: PROJECTORS[0]}, num_qubits) + _embed(
        {first: PROJECTORS[1], second: target_operator}, num_qubits
    )


def _reference_state(features, ry_angle, gate, num_qubits=3):
    ry = np.array(
        [
            [math.cos(ry_angle / 2), -math.sin(ry_angle / 2)],
            [math.sin(ry_angle / 2), math.cos(ry_angle / 2)],
        ]
    )
    state = np.zeros(2**num_qubits, dtype=complex)
    state[0] = 1.0
    state = _embed(dict.fromkeys(range(num_qubits), ry), num_qubits) @ state
    target_operator = PAULI_Z if gate == "cz" else PAULI_X
    for first, second in ENTANGLER_MAP:
        state = _controlled(first, second, target_operator, num_qubits) @ state
    for qubit in range(num_qubits):
        z_angle = -2 * features[2 * qubit + 1]
        x_angle = -2 * features[2 * qubit]
        rz = np.diag([np.exp(-1j * z_angle / 2), np.exp(1j * z_angle / 2)])
        rx = np.array(
            [
                [math.cos(x_angle / 2), -1j * math.sin(x_angle / 2)],
                [-1j * math.sin(x_angle / 2), math.cos(x_angle / 2)],
            ]
        )
        state = _embed({qubit: rx @ rz}, num_qubits) @ state
    return state


@pytest.mark.parametrize("gate", ["cz", "cnot"])
def test_states_match_dense_gate_reference(gate):
    rng = np.random.default_rng(0)
    features = rng.uniform(-2, 1, size=(4, 6))
    angles = rng.uniform(-3, 3, size=4)
    feature_map = CovariantFeatureMap(3, ENTANGLER_MAP, gate, "cpu", torch.float64)
    states = feature_map.states(torch.as_tensor(features), torch.as_tensor(angles))
    for row in range(4):
        expected = _reference_state(features[row], angles[row], gate)
        np.testing.assert_allclose(states[row].numpy(), expected, atol=1e-12)


def test_kernel_is_exact_fidelity_and_counts_evaluations():
    rng = np.random.default_rng(1)
    features = rng.uniform(-2, 1, size=(5, 6))
    feature_map = CovariantFeatureMap(3, ENTANGLER_MAP, "cz", "cpu", torch.float64)
    kernel = FidelityKernel(feature_map, None, 1.0, None)
    angles = ry_angles(0.3, np.full(5, math.pi / 2))
    np.testing.assert_allclose(angles, 0.3)
    matrix = kernel.evaluate(features, angles, features, angles, "training")
    np.testing.assert_allclose(np.diag(matrix), 1.0, atol=1e-12)
    np.testing.assert_allclose(matrix, matrix.T, atol=1e-12)
    assert kernel.evaluations == {"training": 25, "evaluation": 0}
    gram = kernel.gram(features, angles, "evaluation")
    np.testing.assert_allclose(gram, matrix, atol=1e-12)
    assert kernel.evaluations["evaluation"] == 10


def test_kernel_period_in_theta_is_two_pi_not_pi():
    rng = np.random.default_rng(2)
    features = rng.uniform(-2, 1, size=(4, 6))
    feature_map = CovariantFeatureMap(3, ENTANGLER_MAP, "cz", "cpu", torch.float64)
    kernel = FidelityKernel(feature_map, None, 1.0, None)
    base = kernel.gram(features, np.full(4, 0.4), "evaluation")
    full_turn = kernel.gram(features, np.full(4, 0.4 + 2 * math.pi), "evaluation")
    half_turn = kernel.gram(features, np.full(4, 0.4 + math.pi), "evaluation")
    np.testing.assert_allclose(base, full_turn, atol=1e-12)
    assert np.abs(base - half_turn).max() > 1e-3


def test_shot_noise_and_decay_change_the_estimate():
    features = np.random.default_rng(3).uniform(-2, 1, size=(3, 6))
    feature_map = CovariantFeatureMap(3, ENTANGLER_MAP, "cz", "cpu", torch.float64)
    angles = np.full(3, 1.0)
    exact = FidelityKernel(feature_map, None, 1.0, None).evaluate(
        features, angles, features, angles, "training"
    )
    decayed = FidelityKernel(feature_map, None, 0.5, None).evaluate(
        features, angles, features, angles, "training"
    )
    np.testing.assert_allclose(decayed, 0.5 * exact + 0.5 / 8, atol=1e-12)
    sampled = FidelityKernel(feature_map, 100, 1.0, np.random.default_rng(0)).evaluate(
        features, angles, features, angles, "training"
    )
    np.testing.assert_allclose(sampled * 100, np.round(sampled * 100), atol=1e-9)
    assert np.abs(sampled - exact).max() < 0.25
