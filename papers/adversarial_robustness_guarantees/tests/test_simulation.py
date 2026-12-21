"""Focused numerical checks of the simulation primitives used by every experiment."""

from __future__ import annotations

import math

import common  # noqa: F401  (puts the repository root on sys.path)
import pytest
import torch
from adversarial_robustness_guarantees.lib import adversary as adv
from adversarial_robustness_guarantees.lib.circuits import (
    _CLIFFORDS_1Q,
    apply_circuit,
    build_circuit,
    fixed_circuit_z0,
)
from adversarial_robustness_guarantees.lib.encodings import (
    amplitude_encoding,
    angle_encoding,
    dense_encoding,
    encoded_distance,
)
from adversarial_robustness_guarantees.lib.operators import (
    dense_unitary,
    heisenberg,
    local_operator_entanglement,
    measured_operator,
    single_site_operator,
    universal_attack,
)
from adversarial_robustness_guarantees.lib.statevector import (
    PAULI_X,
    PAULI_Y,
    PAULI_Z,
    haar_states,
    haar_unitary,
    product_state,
    u3_matrix,
    z0_expectation,
)

N_QUBITS = 4
DIM = 2**N_QUBITS


@pytest.fixture
def generator():
    return torch.Generator().manual_seed(7)


@pytest.mark.parametrize("family", ["hea", "haar_brickwork", "clifford"])
def test_dense_unitary_is_unitary_and_matches_statevector(family, generator):
    circuit = build_circuit(family, N_QUBITS, 3, 2, generator)
    unitary = dense_unitary(circuit, N_QUBITS, 2)
    identity = torch.eye(DIM, dtype=torch.complex128)
    assert torch.allclose(
        unitary.conj().transpose(-1, -2) @ unitary,
        identity.expand(2, -1, -1),
        atol=1e-10,
    )
    states = haar_states((2, 5), DIM, generator)
    assert torch.allclose(
        apply_circuit(states, circuit, N_QUBITS),
        states @ unitary.transpose(-1, -2),
        atol=1e-10,
    )


def test_heisenberg_matches_dense_conjugation(generator):
    circuit = build_circuit("hea", N_QUBITS, 3, 2, generator)
    unitary = dense_unitary(circuit, N_QUBITS, 2)
    z0 = single_site_operator(PAULI_Z, 0, N_QUBITS)
    expected = unitary.conj().transpose(-1, -2) @ z0 @ unitary
    assert torch.allclose(measured_operator(circuit, N_QUBITS, 2), expected, atol=1e-10)


@pytest.mark.parametrize("family", ["hea", "haar_brickwork", "clifford"])
def test_heisenberg_of_generic_operator_matches_dense(family, generator):
    # Covers the CNOT-permutation fast path (hea, clifford) and general
    # two-qubit gates (haar_brickwork) on a non-Hermitian operator.
    circuit = build_circuit(family, N_QUBITS, 3, 2, generator)
    unitary = dense_unitary(circuit, N_QUBITS, 2)
    operator = torch.randn(2, DIM, DIM, dtype=torch.complex128, generator=generator)
    expected = unitary.conj().transpose(-1, -2) @ operator @ unitary
    assert torch.allclose(heisenberg(operator, circuit, N_QUBITS), expected, atol=1e-10)


def test_fixed_circuit_gradient_matches_plain_autograd(generator):
    circuit = build_circuit("haar_brickwork", N_QUBITS, 4, 2, generator)
    inputs = haar_states((6, N_QUBITS), 2, generator)
    params = torch.rand(
        2, N_QUBITS, 3, generator=generator, dtype=torch.float64, requires_grad=True
    )

    def loss(prediction_fn):
        states = adv.attacked_product_states(inputs, params)
        return (prediction_fn(states) ** 2 + prediction_fn(states)).sum()

    custom = torch.autograd.grad(
        loss(lambda s: fixed_circuit_z0(s, circuit, N_QUBITS)), params
    )[0]
    plain = torch.autograd.grad(
        loss(lambda s: z0_expectation(apply_circuit(s, circuit, N_QUBITS), N_QUBITS)),
        params,
    )[0]
    assert torch.allclose(custom, plain, atol=1e-10)


def test_universal_attack_flips_every_prediction(generator):
    circuit = build_circuit("hea", N_QUBITS, 5, 3, generator)
    states = haar_states((3, 200), DIM, generator)
    clean = z0_expectation(apply_circuit(states, circuit, N_QUBITS), N_QUBITS)
    attacked = z0_expectation(
        apply_circuit(
            adv.apply_universal_attack(states, circuit, N_QUBITS), circuit, N_QUBITS
        ),
        N_QUBITS,
    )
    assert torch.allclose(attacked, -clean, atol=1e-10)
    dense = universal_attack(circuit, N_QUBITS, 3)
    measured = measured_operator(circuit, N_QUBITS, 3)
    assert torch.allclose(
        dense.conj().transpose(-1, -2) @ measured @ dense, -measured, atol=1e-10
    )


def test_approximate_attack_distance_formula(generator):
    circuit = build_circuit("hea", N_QUBITS, 4, 1, generator)
    pauli = torch.tensor([1, 2, 0, 3])
    basis = torch.eye(DIM, dtype=torch.complex128)[None]
    exact_fraction = adv.anticommuting_norm_fraction(circuit, N_QUBITS, pauli, basis)
    rotation = torch.tensor([0.4], dtype=torch.float64)
    w_univ = adv.apply_universal_attack(basis.clone(), circuit, N_QUBITS)[0].T
    w_approx = adv.apply_approximate_attack(
        basis.clone(), circuit, N_QUBITS, pauli, rotation
    )[0].T
    # Rows of the result are W|b>, so the transposes are the dense operators.
    distance = torch.linalg.matrix_norm(w_approx - w_univ) / math.sqrt(DIM)
    expected = 2 * math.sin(0.4) * math.sqrt(float(exact_fraction))
    assert math.isclose(float(distance), expected, rel_tol=1e-9)


def test_multi_angle_attack_predictions_match_direct_application(generator):
    circuit = build_circuit("hea", N_QUBITS, 4, 2, generator)
    states = haar_states((2, 6), DIM, generator)
    pauli = torch.tensor([3, 0, 1, 2])
    angles = torch.tensor([[0.0, 0.0], [0.3, 1.1], [1.2, 0.5]], dtype=torch.float64)
    fast = adv.approximate_attack_predictions(states, circuit, N_QUBITS, pauli, angles)
    for row, row_angles in enumerate(angles):
        attacked = adv.apply_approximate_attack(
            states, circuit, N_QUBITS, pauli, row_angles
        )
        direct = z0_expectation(apply_circuit(attacked, circuit, N_QUBITS), N_QUBITS)
        assert torch.allclose(fast[row], direct, atol=1e-10)


def test_loe_zero_for_local_operator_and_near_page_for_haar(generator):
    x0 = single_site_operator(PAULI_X, 0, N_QUBITS)
    zero = local_operator_entanglement(x0, N_QUBITS, [1, 2, 3])
    assert torch.allclose(zero["S1"], torch.zeros_like(zero["S1"]), atol=1e-9)
    n_large = 6
    haar = haar_unitary(1, 2**n_large, generator)
    page = local_operator_entanglement(haar, n_large, [n_large // 2])
    # Page value for two halves of dimension m = 4^(n/2): log2 m - 1 / (2 ln 2).
    assert abs(float(page["S1"][0, 0]) - (n_large - 1 / (2 * math.log(2)))) < 0.15


def test_clifford_operator_has_zero_loe(generator):
    assert _CLIFFORDS_1Q.shape == (24, 2, 2)
    circuit = build_circuit("clifford", N_QUBITS, 6, 2, generator)
    entropies = local_operator_entanglement(
        universal_attack(circuit, N_QUBITS, 2), N_QUBITS, [1, 2, 3]
    )
    assert float(entropies["S2"].max()) < 1e-8


def test_u3_is_unitary_and_identity_at_zero():
    params = torch.tensor([[0.0, 0.0, 0.0], [0.3, 1.2, -0.7]], dtype=torch.float64)
    gates = u3_matrix(params)
    assert torch.allclose(gates[0], torch.eye(2, dtype=torch.complex128))
    assert torch.allclose(
        gates[1].conj().T @ gates[1], torch.eye(2, dtype=torch.complex128), atol=1e-12
    )


def test_encodings_match_paper_formulas():
    features = torch.tensor([[0.3, 1.1]], dtype=torch.float64)
    angle = angle_encoding(features)
    expected = torch.linalg.matrix_exp(-1j * 0.3 * PAULI_Y) @ torch.tensor(
        [1, 0], dtype=torch.complex128
    )
    assert torch.allclose(angle[0, 0], expected)
    dense = dense_encoding(features)
    expected_dense = (
        torch.linalg.matrix_exp(-1j * 1.1 * PAULI_Z)
        @ torch.linalg.matrix_exp(-1j * 0.3 * PAULI_Y)
        @ torch.tensor([1, 0], dtype=torch.complex128)
    )
    assert torch.allclose(dense[0, 0], expected_dense)
    amplitude = amplitude_encoding(torch.tensor([[3.0, 4.0, 0.0]], dtype=torch.float64))
    assert torch.allclose(
        amplitude, torch.tensor([[0.6, 0.8, 0.0, 0.0]], dtype=torch.complex128)
    )
    same = encoded_distance("angle", features, features)
    assert torch.allclose(same, torch.zeros_like(same))


def test_theorem1_inequality_on_random_perturbations(generator):
    circuit = build_circuit("hea", N_QUBITS, 4, 1, generator)
    measured = measured_operator(circuit, N_QUBITS, 1)[0]
    states = haar_states((500,), DIM, generator)
    perturbation = haar_unitary(1, DIM, generator)[0]
    perturbed = states @ perturbation.T
    clean = torch.einsum("si,ij,sj->s", states.conj(), measured, states).real
    attacked = torch.einsum("si,ij,sj->s", perturbed.conj(), measured, perturbed).real
    distance = 2 * torch.sqrt(1 - (states.conj() * perturbed).sum(-1).abs() ** 2)
    assert bool(((clean - attacked).abs() <= distance + 1e-10).all())


def test_product_state_ordering():
    zero = torch.tensor([1, 0], dtype=torch.complex128)
    one = torch.tensor([0, 1], dtype=torch.complex128)
    state = product_state(torch.stack([one, zero, zero])[None])
    # Qubit 0 is the most significant bit: |100> is basis index 4.
    assert int(state[0].abs().argmax()) == 4


@pytest.mark.parametrize("depth", [1, 4])
def test_haar_initialised_classifier_is_the_fig2c_random_circuit(depth):
    from adversarial_robustness_guarantees.lib.circuits import haar_brickwork
    from adversarial_robustness_guarantees.lib.classifiers import (
        QuantumBrickworkClassifier,
    )

    model = QuantumBrickworkClassifier(
        N_QUBITS, depth, 0.0, torch.Generator().manual_seed(3), init="haar"
    )
    reference = haar_brickwork(N_QUBITS, depth, 1, torch.Generator().manual_seed(3))
    gates = model.gate_matrices().detach()
    expected = torch.cat([op.matrix for layer in reference for op in layer])
    assert torch.allclose(gates, expected, atol=1e-10)
    states = haar_states((1, 8), DIM, torch.Generator().manual_seed(4))
    model_circuit = model.frozen_circuit(1)
    assert torch.allclose(
        z0_expectation(apply_circuit(states, model_circuit, N_QUBITS), N_QUBITS),
        z0_expectation(apply_circuit(states, reference, N_QUBITS), N_QUBITS),
        atol=1e-10,
    )
