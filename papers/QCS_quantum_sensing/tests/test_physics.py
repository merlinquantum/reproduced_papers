"""Numerical checks of the sensor models and the Bayes classifier."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from lib.bayes import bayes_error_binomial, ramsey_prob_one
from lib.qubit_sensors import (
    GeneralUnitaryQS,
    MultinomialSampler,
    QSPSensor,
    build_sensor,
)
from lib.tasks import interval_task_1d
from scipy.linalg import expm

SZ = np.diag([1.0, -1.0]).astype(complex)
SX = np.array([[0, 1], [1, 0]], dtype=complex)
HADAMARD = expm(-1j * (np.pi / 2) * (SZ + SX) / np.sqrt(2))


def _dense_authors_circuit(theta, zeta, u):
    """Dense single-qubit version of the authors' NQS_MQ_QSP_Model forward pass."""
    psi = HADAMARD @ np.array([1, 0], dtype=complex)
    for layer in range(zeta.shape[0]):
        psi = expm(-0.5j * theta[layer] * SZ) @ psi
        psi = (
            np.cos(u + zeta[layer]) * np.eye(2) + 1j * np.sin(u + zeta[layer]) * SX
        ) @ psi
    psi = expm(-0.5j * theta[-1] * SZ) @ psi
    return np.abs(HADAMARD @ psi) ** 2


def test_qsp_sensor_matches_dense_circuit():
    model = QSPSensor(
        1, 5, 1, 1, 2, exact_probabilities=True, generator=np.random.default_rng(3)
    )
    u = np.linspace(0, np.pi / 4, 7)
    got = model.qubit_probabilities(torch.tensor(u[:, None]))[:, 0, :].detach().numpy()
    theta = model.theta.detach().numpy()[:, 0]
    zeta = model.zeta.detach().numpy()[:, 0]
    expected = np.array([_dense_authors_circuit(theta, zeta, value) for value in u])
    np.testing.assert_allclose(got, expected, atol=1e-12)


def test_ramsey_qs_matches_paper_response():
    model = build_sensor(
        {
            "sensor": "qs_ramsey",
            "num_qubits": 1,
            "num_layers": 1,
            "num_shots": 1,
            "ramsey_zeta": -3 * np.pi / 8,
        },
        1,
        2,
        np.random.default_rng(0),
    )
    theta = np.linspace(0, np.pi / 4, 11)
    prob_zero = (
        model.qubit_probabilities(torch.tensor(theta[:, None]))[:, 0, 0]
        .detach()
        .numpy()
    )
    np.testing.assert_allclose(
        prob_zero, 1 - np.sin(theta - 3 * np.pi / 8) ** 2, atol=1e-12
    )


def test_two_qubit_joint_probabilities_are_product_of_marginals():
    model = QSPSensor(
        2, 3, 1, 2, 2, exact_probabilities=True, generator=np.random.default_rng(1)
    )
    u = torch.rand(5, 2, dtype=torch.float64)
    marginals = model.qubit_probabilities(u)
    joint = model.joint_probabilities(u)
    assert torch.allclose(joint.sum(dim=1), torch.ones(5, dtype=torch.float64))
    # bitstring index 2 = |10>: qubit 0 in 1, qubit 1 in 0
    assert torch.allclose(joint[:, 2], marginals[:, 0, 1] * marginals[:, 1, 0])


def test_ramsey_bayes_error_matches_paper_fig2():
    task = interval_task_1d(num_regions=6, num_samples=5)
    grid = np.linspace(0, np.pi / 4, 4001)
    error = bayes_error_binomial(ramsey_prob_one(grid), grid, task.class_intervals, 64)
    # Paper Fig. 2f: QS 41.1% (caption) / 41.0% (text) at N = 2^6
    assert 100 * error == pytest.approx(41.0, abs=0.15)


def test_bayes_error_limits():
    task = interval_task_1d(num_regions=1, num_samples=5)
    grid = np.linspace(0, np.pi / 4, 2001)
    step = np.where(grid > np.pi / 8, 1.0, 0.0)
    assert bayes_error_binomial(step, grid, task.class_intervals, 1) == pytest.approx(
        0.0, abs=1e-3
    )
    assert bayes_error_binomial(
        np.full_like(grid, 0.3), grid, task.class_intervals, 8
    ) == pytest.approx(0.5)


def test_multinomial_sampler_is_straight_through():
    probs = torch.tensor([[0.2, 0.8]], dtype=torch.float64, requires_grad=True)
    frequencies = MultinomialSampler.apply(probs, 16)
    assert torch.isclose(frequencies.sum(), torch.tensor(1.0, dtype=torch.float64))
    (frequencies * torch.tensor([[1.0, 3.0]], dtype=torch.float64)).sum().backward()
    assert torch.equal(probs.grad, torch.tensor([[1.0, 3.0]], dtype=torch.float64))


def test_general_unitary_qs_starts_at_hadamard_and_trains_its_unitaries():
    model = GeneralUnitaryQS(
        2,
        4,
        2,
        2,
        angle_factor=2.0,
        exact_probabilities=True,
        generator=np.random.default_rng(0),
    )
    unitary = model._unitary(model.probe_generator).detach().numpy()
    np.testing.assert_allclose(unitary, np.kron(HADAMARD, HADAMARD), atol=1e-12)
    model(torch.rand(3, 2, dtype=torch.float64)).sum().backward()
    assert (
        model.probe_generator.grad is not None
        and model.probe_generator.grad.abs().sum() > 0
    )
    assert model.measurement_generator.grad.abs().sum() > 0


def test_general_unitary_angle_factor_matches_qsp_convention_for_one_qubit():
    """With f = 2 and H probe/measurement, the 1-qubit QS fringe has period pi in u."""
    model = GeneralUnitaryQS(
        1,
        1,
        1,
        2,
        angle_factor=2.0,
        exact_probabilities=True,
        generator=np.random.default_rng(0),
    )
    u = torch.tensor([[0.1], [0.1 + np.pi]], dtype=torch.float64)
    probs = model.joint_probabilities(u)
    assert torch.allclose(probs[0], probs[1])
    half = GeneralUnitaryQS(
        1,
        1,
        1,
        2,
        angle_factor=1.0,
        exact_probabilities=True,
        generator=np.random.default_rng(0),
    )
    half_probs = half.joint_probabilities(u)
    assert not torch.allclose(half_probs[0], half_probs[1])
