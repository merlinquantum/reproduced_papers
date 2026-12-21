"""Numerical checks of the QCBM simulation, the MMD loss and the Eq. (2) gradient."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from common import PROJECT_DIR  # noqa: F401  (makes the paper package importable)
from qcbm_differentiable_learning.lib.data import (
    bars_and_stripes_distribution,
    basis_bits,
    build_target,
    gaussian_mixture_distribution,
)
from qcbm_differentiable_learning.lib.mmd import MixtureOfGaussiansMMD
from qcbm_differentiable_learning.lib.objective import QcbmObjective
from qcbm_differentiable_learning.lib.qcbm import QcbmCircuit, cnot_layer_source_index

PAULI_X = np.array([[0, 1], [1, 0]], dtype=complex)


def rz(angle):
    return np.diag([np.exp(-0.5j * angle), np.exp(0.5j * angle)])


def rx(angle):
    return np.cos(angle / 2) * np.eye(2) - 1j * np.sin(angle / 2) * PAULI_X


def dense_probabilities(theta, num_qubits, depth, pairs):
    """Independent reference: dense 2^n x 2^n matrices built with Kronecker products."""
    size = 2**num_qubits
    state = np.zeros(size, dtype=complex)
    state[0] = 1.0
    offset = 0
    for layer in range(depth + 1):
        if layer > 0:
            for control, target in pairs:
                matrix = np.zeros((size, size))
                for x in range(size):
                    control_bit = (x >> (num_qubits - 1 - control)) & 1
                    y = x ^ (control_bit << (num_qubits - 1 - target))
                    matrix[y, x] = 1.0
                state = matrix @ state
        gates = []
        for _ in range(num_qubits):
            if layer == 0:
                t1, t2, t3 = theta[offset], theta[offset + 1], 0.0
                offset += 2
            elif layer == depth:
                t1, t2, t3 = 0.0, theta[offset], theta[offset + 1]
                offset += 2
            else:
                t1, t2, t3 = theta[offset : offset + 3]
                offset += 3
            gates.append(rz(t1) @ rx(t2) @ rz(t3))
        # Parameters of a layer are stored qubit-major, so rebuild in that order.
        full = gates[0]
        for gate in gates[1:]:
            full = np.kron(full, gate)
        state = full @ state
    return np.abs(state) ** 2


@pytest.mark.parametrize("depth", [1, 2, 3])
def test_circuit_matches_dense_reference(depth):
    num_qubits, pairs = 3, [(0, 1), (2, 1)]
    circuit = QcbmCircuit(num_qubits, depth, pairs)
    rng = np.random.default_rng(depth)
    theta = rng.uniform(0, 2 * np.pi, circuit.num_parameters)
    expected = dense_probabilities(theta, num_qubits, depth, pairs)
    observed = circuit.probabilities(torch.as_tensor(theta[None, :]))[0].numpy()
    np.testing.assert_allclose(observed, expected, atol=1e-12)
    assert observed.sum() == pytest.approx(1.0)


def test_parameter_count_matches_paper_footnote():
    circuit = QcbmCircuit(9, 10, [(i, i + 1) for i in range(8)])
    assert (
        circuit.num_parameters == 279
    )  # (3d + 1) n with n = 9, d = 10 (paper footnote 66)
    assert len(circuit.layer_of_parameter()) == 279


def test_cnot_gather_index_is_permutation():
    source = cnot_layer_source_index(4, [(0, 1), (1, 2), (3, 0)])
    assert sorted(source.tolist()) == list(range(16))


def test_data_generators():
    distribution = bars_and_stripes_distribution(3, 3)
    assert distribution.shape == (512,)
    assert int((distribution > 0).sum()) == 14
    assert distribution.sum() == pytest.approx(1.0)
    mixture = gaussian_mixture_distribution(10)
    assert mixture.shape == (1024,) and mixture.sum() == pytest.approx(1.0)
    assert mixture[292] > mixture[512] < mixture[731]
    assert basis_bits(3)[1].tolist() == [0, 0, 1]  # qubit 0 is the most significant bit


def test_gaussian_mixture_target_splits():
    cfg = {
        "name": "gaussian_mixture",
        "num_qubits": 6,
        "data_seed": 1,
        "num_train_samples": 500,
        "num_validation_samples": 50,
        "num_test_samples": 40,
    }
    target = build_target(cfg)
    assert [len(target.splits[key]) for key in ("train", "validation", "test")] == [
        500,
        50,
        40,
    ]
    assert target.training_distribution.sum() == pytest.approx(1.0)


def test_mmd_properties():
    target = bars_and_stripes_distribution(2, 2)
    mmd = MixtureOfGaussiansMMD(4, [0.5, 1.0], "hamming", "mean")
    assert mmd.loss(target, target) == pytest.approx(0.0, abs=1e-15)
    uniform = np.full(16, 1 / 16)
    assert mmd.loss(uniform, target) > 0.0
    np.testing.assert_allclose(mmd.kernel, mmd.kernel.T)
    assert (
        np.linalg.eigvalsh(mmd.kernel).min() > -1e-12
    )  # a Gaussian kernel is positive semidefinite


def _small_objective(measurement_batch_size, seed=0):
    num_qubits, depth = 4, 2
    target = bars_and_stripes_distribution(2, 2)
    circuit = QcbmCircuit(num_qubits, depth, [(0, 1), (1, 3), (3, 2)])
    mmd = MixtureOfGaussiansMMD(num_qubits, [0.5, 1.0, 2.0], "hamming", "mean")
    objective = QcbmObjective(
        circuit, mmd, target, measurement_batch_size, np.random.default_rng(seed)
    )
    theta = np.random.default_rng(7).uniform(0, 2 * np.pi, circuit.num_parameters)
    return objective, theta


def test_parameter_shift_equals_autograd_and_finite_difference():
    objective, theta = _small_objective(None)
    shift = objective.parameter_shift_evaluation(theta)
    autograd = objective.autograd_evaluation(theta)
    finite = objective.finite_difference_gradient(theta, 1e-5)
    np.testing.assert_allclose(shift.gradient, autograd.gradient, atol=1e-12)
    np.testing.assert_allclose(shift.gradient, finite, atol=1e-8)
    assert shift.loss_exact == pytest.approx(autograd.loss_exact)


def test_sampled_gradient_is_close_for_large_n_and_counts_measurements():
    objective, theta = _small_objective(200000)
    exact = objective.autograd_evaluation(theta).gradient
    sampled = objective.parameter_shift_evaluation(theta)
    assert sampled.measurements == (2 * len(theta) + 1) * 200000  # paper footnote 66
    assert np.abs(sampled.gradient - exact).max() < 5e-3


def test_dataloader_one_batch_shapes():
    from common import load_runtime_ready_config
    from qcbm_differentiable_learning.lib.data import build_dataloader

    cfg = load_runtime_ready_config()
    bits, indices = next(iter(build_dataloader(cfg, split="train")))
    assert tuple(bits.shape) == (14, 9)  # the 14 valid 3x3 Bars-and-Stripes patterns
    assert tuple(indices.shape) == (14,)
    cfg["dataset"].update(
        name="gaussian_mixture",
        num_qubits=6,
        batch_size=32,
        num_train_samples=200,
        num_validation_samples=20,
        num_test_samples=20,
    )
    bits, indices = next(iter(build_dataloader(cfg, split="train")))
    assert tuple(bits.shape) == (32, 6)
