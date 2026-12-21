from __future__ import annotations

import numpy as np
import pytest
import torch
from lib import circuits
from lib.qcnnfs import (
    conv_features,
    conv_good_probability,
    fc_probabilities,
    pool_good_probability,
    qae_outcome_distribution,
    window_sums,
)
from qiskit import QuantumCircuit, QuantumRegister


@pytest.fixture(scope="module")
def image_and_kernel():
    rng = np.random.default_rng(7)
    image = rng.random((4, 4))
    image /= np.linalg.norm(image)
    return image, rng.normal(size=(2, 2))


def test_draper_adder_adds_shifted_values():
    a, b = QuantumRegister(2, "a"), QuantumRegister(3, "b")
    circuit = QuantumCircuit(a, b)
    circuit.x(a[0])
    circuit.x(a[1])  # a = 3
    circuit.x(b[0])  # b = 1
    circuits.add_shifted(circuit, list(a), list(b), shift=1)  # b = 1 + 3 * 2 = 7
    probabilities = circuits.simulate_statevector(circuit).probabilities([3, 4, 2])
    assert np.isclose(probabilities[7], 1.0)


@pytest.mark.parametrize("stride", [1, 2])
def test_conv_circuit_matches_eq12(image_and_kernel, stride):
    image, kernel = image_and_kernel
    conv = circuits.build_conv_circuit(image, kernel, stride)
    state = circuits.simulate_statevector(conv.circuit)
    expected = conv_good_probability(
        conv_features(
            torch.as_tensor(image)[None, None], torch.as_tensor(kernel), stride
        )[0],
        2,
    ).numpy()
    assert np.allclose(
        circuits.conv_good_probabilities(conv, state), expected, atol=1e-10
    )
    assert circuits.conv_index_violations(conv, state, stride) == 0


def test_conv_qae_matches_brassard_distribution(image_and_kernel):
    image, kernel = image_and_kernel
    conv = circuits.build_conv_circuit(image, kernel, 2)
    circuit, evaluation = circuits.build_conv_qae_circuit(conv, 2)
    state = circuits.simulate_statevector(circuit)
    simulated = circuits.conv_qae_distribution(circuit, conv, evaluation, state)
    exact = conv_good_probability(
        conv_features(torch.as_tensor(image)[None, None], torch.as_tensor(kernel), 2)[
            0
        ],
        2,
    )
    analytic = qae_outcome_distribution(exact, 2).numpy() / conv.conv_side**2
    assert 0.5 * np.abs(simulated - analytic).sum() < 1e-10


def test_pool_and_fc_circuits_match_eq25_and_eq32(image_and_kernel):
    image, kernel = image_and_kernel
    features = conv_features(
        torch.as_tensor(image)[None, None], torch.as_tensor(kernel), 1
    )[0]
    pool = circuits.build_pool_circuit(features.numpy(), 2, 2, feature_bits=4)
    state = circuits.simulate_statevector(pool.circuit)
    quantized = torch.as_tensor(pool.quantized_features)
    expected = pool_good_probability(
        window_sums(quantized[None], 2, 2)[0], 2, 3
    ).numpy()
    assert np.allclose(
        circuits.pool_good_probabilities(pool, state), expected, atol=1e-10
    )

    weights = np.array([[0.4, -0.9, 0.2, 1.0], [-0.3, 0.6, -1.0, 0.1]])
    fc = circuits.build_fc_circuit(
        np.array([[0.5, -0.25], [0.75, 0.0]]), weights, feature_bits=4
    )
    state = circuits.simulate_statevector(fc.circuit)
    expected = fc_probabilities(
        torch.as_tensor(fc.quantized_features).reshape(1, -1), torch.as_tensor(weights)
    )[0].numpy()
    assert np.allclose(circuits.fc_class_probabilities(fc, state), expected, atol=1e-10)
