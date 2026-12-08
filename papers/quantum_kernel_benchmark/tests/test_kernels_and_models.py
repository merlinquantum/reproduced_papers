from __future__ import annotations

import numpy as np
import pytest
import torch
from common import PROJECT_DIR  # noqa: F401  (adds the repository to sys.path)
from lib.circuits import CIRCUIT_NAMES, build_encoding_circuit
from lib.estimators import GramMatrixNotPositiveDefiniteError, PrecomputedKernelRidge
from lib.kernels import (
    MEASUREMENTS,
    KernelSpec,
    embed,
    gram_matrix,
    outer_kernel_matrix,
)
from lib.statevector import fidelity_matrix, pauli_expectations, simulate
from sklearn.kernel_ridge import KernelRidge

PAULI = {
    "I": np.eye(2, dtype=complex),
    "X": np.array([[0, 1], [1, 0]], dtype=complex),
    "Y": np.array([[0, -1j], [1j, 0]], dtype=complex),
    "Z": np.array([[1, 0], [0, -1]], dtype=complex),
}


def _dense_operator(letters):
    """Kronecker product with qubit 0 as the most significant factor."""
    operator = np.array([[1.0 + 0j]])
    for letter in letters:
        operator = np.kron(operator, PAULI[letter])
    return operator


def _random_states(num_qubits, batch, seed):
    rng = np.random.default_rng(seed)
    raw = rng.normal(size=(batch, 2**num_qubits)) + 1j * rng.normal(
        size=(batch, 2**num_qubits)
    )
    raw /= np.linalg.norm(raw, axis=1, keepdims=True)
    return torch.as_tensor(raw, dtype=torch.complex128)


def test_pauli_expectations_match_dense_operators():
    num_qubits = 3
    states = _random_states(num_qubits, batch=4, seed=0)
    values = pauli_expectations(states, one_body="XYZ", two_body="XYZ").numpy()
    expected = []
    for letter in "XYZ":
        for qubit in range(num_qubits):
            letters = ["I"] * num_qubits
            letters[qubit] = letter
            expected.append(letters)
    for letter in "XYZ":
        for first in range(num_qubits):
            for second in range(first + 1, num_qubits):
                letters = ["I"] * num_qubits
                letters[first] = letters[second] = letter
                expected.append(letters)
    assert values.shape == (4, len(expected))
    psi = states.numpy()
    for column, letters in enumerate(expected):
        operator = _dense_operator(letters)
        reference = np.einsum("bi,ij,bj->b", psi.conj(), operator, psi).real
        np.testing.assert_allclose(values[:, column], reference, atol=1e-12)


@pytest.mark.parametrize("measurement", sorted(MEASUREMENTS))
def test_measurement_feature_counts(measurement):
    """Eqs. (10)-(14): n features per one-body Pauli, n(n-1)/2 per two-body."""
    num_qubits = 4
    one_body, two_body = MEASUREMENTS[measurement]
    states = _random_states(num_qubits, batch=2, seed=1)
    values = pauli_expectations(states, one_body, two_body)
    assert values.shape[1] == len(one_body) * 4 + len(two_body) * 6


@pytest.mark.parametrize("name", CIRCUIT_NAMES)
def test_states_are_normalized_and_fidelity_is_a_kernel(name):
    encoding = build_encoding_circuit(name, 4, 4, 2, parameter_seed=0)
    features = np.random.default_rng(0).uniform(-0.8, 0.8, size=(7, 4))
    states = simulate(encoding.compiled, features, encoding.parameters)
    np.testing.assert_allclose(states.abs().pow(2).sum(dim=1).numpy(), 1.0, atol=1e-12)
    gram = fidelity_matrix(states, states).numpy()
    np.testing.assert_allclose(np.diag(gram), 1.0, atol=1e-12)
    np.testing.assert_allclose(gram, gram.T, atol=1e-12)
    assert np.linalg.eigvalsh(gram).min() > -1e-10


def test_separable_circuit_fidelity_has_the_closed_form():
    """One RX layer: |<psi(x)|psi(x')>|^2 = prod_i cos^2((x_i - x'_i) / 2)."""
    encoding = build_encoding_circuit("SeparableRx", 3, 3, 1, parameter_seed=0)
    features = np.random.default_rng(3).uniform(-1.5, 1.5, size=(5, 3))
    states = simulate(encoding.compiled, features, encoding.parameters)
    difference = features[:, None, :] - features[None, :, :]
    expected = np.prod(np.cos(difference / 2) ** 2, axis=2)
    np.testing.assert_allclose(
        fidelity_matrix(states, states).numpy(), expected, atol=1e-12
    )


def test_arccos_circuit_rejects_features_outside_its_domain():
    encoding = build_encoding_circuit("ChebyshevPQC", 2, 2, 1, parameter_seed=0)
    assert encoding.feature_bounds == (-1.0, 1.0)
    with pytest.raises(ValueError):
        simulate(encoding.compiled, np.array([[0.2, 1.5]]), encoding.parameters)


def test_outer_kernels_follow_the_paper_formulas():
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=(4, 3)), rng.normal(size=(5, 3))
    distance = np.linalg.norm(a[:, None] - b[None], axis=2)
    gaussian = outer_kernel_matrix("gaussian", {"gamma": 0.3}, a, b)
    np.testing.assert_allclose(gaussian, np.exp(-0.3 * distance**2))
    scaled = np.sqrt(3) * distance / 1.7
    matern = outer_kernel_matrix("matern", {"length_scale": 1.7}, a, b)
    np.testing.assert_allclose(matern, (1 + scaled) * np.exp(-scaled))  # Eq. (A2)
    rational = outer_kernel_matrix(
        "rationalquadratic", {"alpha": 0.8, "length_scale": 1.7}, a, b
    )
    np.testing.assert_allclose(
        rational,
        (1 + distance**2 / (2 * 0.8 * 1.7**2)) ** (-0.8),  # Eq. (A3)
    )


def test_projected_kernel_gram_is_gaussian_of_expectations():
    spec = KernelSpec("PQK", "gaussian", "XYZ1")
    encoding = build_encoding_circuit("YZ_CX", 3, 3, 1, parameter_seed=0)
    features = np.random.default_rng(1).uniform(-1, 1, size=(6, 3))
    embedded = embed(spec, encoding, features)
    assert embedded.shape == (6, 9)
    gram = gram_matrix(spec, {"gamma": 2.0}, embedded, embedded)
    np.testing.assert_allclose(np.diag(gram), 1.0)
    assert gram.shape == (6, 6)


def test_kernel_spec_validation():
    with pytest.raises(ValueError):
        KernelSpec("FQK", "gaussian")
    with pytest.raises(ValueError):
        KernelSpec("PQK", "gaussian", "nope")
    with pytest.raises(ValueError):
        KernelSpec("classical", "linear")


def test_kernel_ridge_matches_scikit_learn():
    rng = np.random.default_rng(0)
    points = rng.normal(size=(20, 2))
    targets = rng.normal(size=20)
    gram = outer_kernel_matrix("gaussian", {"gamma": 0.5}, points, points)
    ours = PrecomputedKernelRidge(alpha=0.1).fit(gram, targets).predict(gram)
    reference = KernelRidge(kernel="precomputed", alpha=0.1).fit(gram, targets)
    np.testing.assert_allclose(ours, reference.predict(gram), atol=1e-10)


def test_kernel_ridge_reports_an_indefinite_matrix():
    indefinite = np.array([[1.0, 2.0], [2.0, 1.0]])
    with pytest.raises(GramMatrixNotPositiveDefiniteError):
        PrecomputedKernelRidge(alpha=1e-12).fit(indefinite, np.array([1.0, 0.0]))
