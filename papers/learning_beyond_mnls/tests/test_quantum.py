"""Tests for the quantum signal models S2-S4 (LOG.md, Required generator tests)."""

from __future__ import annotations

import math

import numpy as np
import pytest
from common import PROJECT_DIR  # noqa: F401
from learning_beyond_mnls.lib import data, quantum


def _balanced_ternary_nonzero_digits(value: int) -> int:
    count = 0
    while value != 0:
        remainder = value % 3
        if remainder == 2:
            remainder = -1
        count += remainder != 0
        value = (value - remainder) // 3
    return count


def test_haar_unitarity():
    U = quantum.haar_unitary(np.random.default_rng(0), 16)
    assert np.max(np.abs(U.conj().T @ U - np.eye(16))) < 1e-12


def test_haar_moments():
    N, draws = 4, 4000
    rng = np.random.default_rng(1)
    second, fourth = [], []
    for _ in range(draws):
        u = quantum.haar_unitary(rng, N)[0, 1]
        second.append(abs(u) ** 2)
        fourth.append(abs(u) ** 4)
    for values, expected in ((second, 1 / N), (fourth, 2 / (N * (N + 1)))):
        values = np.array(values)
        assert abs(values.mean() - expected) < 3 * values.std(ddof=1) / math.sqrt(draws)


@pytest.mark.parametrize("N", [4, 8, 16, 32, 64])
def test_golomb_rulers_have_distinct_differences(N):
    marks = quantum.golomb_ruler(N)
    assert len(marks) == N
    assert quantum.is_golomb_ruler(marks)
    _, multiplicity = quantum.spectrum_multiplicity(np.array(marks, dtype=float))
    assert multiplicity.max() == N  # zero frequency only; every other difference once
    assert np.sort(multiplicity)[-2] == 1


def test_is_golomb_ruler_rejects_repeats():
    assert not quantum.is_golomb_ruler([0, 1, 2])


@pytest.mark.parametrize("n", [2, 3, 4, 5])
def test_ternary_spectrum_multiplicity(n):
    frequencies, multiplicity = quantum.spectrum_multiplicity(
        quantum.encoding_eigenvalues("ternary", n)
    )
    width = (3**n - 1) // 2
    assert frequencies.min() == -width and frequencies.max() == width
    for w, r in zip(frequencies, multiplicity):
        assert r == 2 ** (n - _balanced_ternary_nonzero_digits(int(w)))


def test_pauli_spectrum_multiplicity():
    n = 4
    frequencies, multiplicity = quantum.spectrum_multiplicity(
        quantum.encoding_eigenvalues("pauli", n)
    )
    assert np.array_equal(frequencies, np.arange(-n, n + 1))
    assert np.array_equal(multiplicity, [math.comb(2 * n, n + w) for w in frequencies])


@pytest.mark.parametrize(
    "encoding,n", [("ternary", 3), ("golomb", 3), ("pauli", 3), ("ternary", 5)]
)
@pytest.mark.parametrize("observable_name", ["Z0", "X0"])
def test_simple_model_reconstruction_matches_circuit(encoding, n, observable_name):
    rng = np.random.default_rng(2)
    N = 2**n
    V = quantum.haar_unitary(rng, N)
    eigenvalues = quantum.encoding_eigenvalues(encoding, n)
    O = quantum.observable(n, observable_name)  # noqa: E741
    frequencies, coefficients = quantum.simple_model_coefficients(V, O, eigenvalues)
    x = rng.uniform(0, 2 * np.pi, 25)
    direct = quantum.evaluate_circuit(
        x, np.full(N, 1 / math.sqrt(N), dtype=complex), eigenvalues, V, O
    )
    assert (
        np.max(
            np.abs(
                direct - quantum.evaluate_fourier_series(frequencies, coefficients, x)
            )
        )
        < 1e-10
    )
    # Hermitian symmetry: c_{-w} = conj(c_w)
    assert np.allclose(coefficients[::-1], coefficients.conj(), atol=1e-12)


@pytest.mark.parametrize("encoding", ["pauli", "ternary"])
def test_reuploading_reconstruction_matches_circuit(encoding):
    rng = np.random.default_rng(3)
    n = 3
    N = 2**n
    V1, V2 = quantum.haar_unitary(rng, N), quantum.haar_unitary(rng, N)
    eigenvalues = quantum.encoding_eigenvalues(encoding, n)
    O = quantum.observable(n, "Z0")  # noqa: E741
    frequencies, coefficients = quantum.reuploading_coefficients(V1, V2, O, eigenvalues)
    x = rng.uniform(0, 2 * np.pi, 25)
    direct = quantum.evaluate_circuit(x, V1[:, 0], eigenvalues, V2, O)
    assert (
        np.max(
            np.abs(
                direct - quantum.evaluate_fourier_series(frequencies, coefficients, x)
            )
        )
        < 1e-10
    )


def test_norm_summary_identities():
    rng = np.random.default_rng(4)
    n = 3
    eigenvalues = quantum.encoding_eigenvalues(
        "pauli", n
    )  # degenerate: c_0 can be nonzero
    frequencies, multiplicity = quantum.spectrum_multiplicity(eigenvalues)
    V = quantum.haar_unitary(rng, 2**n)
    freqs, coefficients = quantum.simple_model_coefficients(
        V, quantum.observable(n, "Z0"), eigenvalues
    )
    row = quantum.norm_summary(freqs, coefficients, multiplicity)
    x = rng.uniform(0, 2 * np.pi, 400000)
    values = quantum.evaluate_fourier_series(freqs, coefficients, x)
    p = row["spectrum_size_positive"]
    # Prop. 1 with exact moments: ||beta||^2 = p (2 E f^2 - E[f]^2)
    assert np.isclose(
        row["norm_sq_real_p_pos"], p * (2 * row["mean_sq_x"] - row["c0_real"] ** 2)
    )
    assert abs(np.mean(values**2) - row["mean_sq_x"]) < 5 * np.std(
        values**2
    ) / math.sqrt(x.size)
    assert abs(np.var(values) - row["var_x"]) < 0.01 * max(row["var_x"], 1e-3)


def test_real_feature_weights_reproduce_model():
    rng = np.random.default_rng(5)
    for encoding, include_constant in (("ternary", False), ("pauli", True)):
        n = 3
        eigenvalues = quantum.encoding_eigenvalues(encoding, n)
        V = quantum.haar_unitary(rng, 2**n)
        frequencies, coefficients = quantum.simple_model_coefficients(
            V, quantum.observable(n, "Z0"), eigenvalues
        )
        width = int(frequencies.max())
        omegas = data.integer_spectrum(1, p=width)
        beta = quantum.real_feature_weights(
            frequencies, coefficients, omegas, include_constant
        )
        X = rng.uniform(0, 2 * np.pi, (30, 1))
        Phi = data.fourier_features(X, omegas, include_constant)
        assert (
            np.max(
                np.abs(
                    Phi @ beta
                    - quantum.evaluate_fourier_series(
                        frequencies, coefficients, X[:, 0]
                    )
                )
            )
            < 1e-10
        )


def test_real_feature_weights_rejects_missing_constant():
    n = 2
    eigenvalues = quantum.encoding_eigenvalues("pauli", n)
    # A = Z0 + I has Tr(A) != 0, so c_0 = 1 under |+>: the map needs a constant feature.
    A = quantum.observable(n, "Z0") + np.eye(4)
    frequencies, coefficients = quantum.fourier_coefficients(
        A, quantum.plus_state_density(4), eigenvalues
    )
    with pytest.raises(ValueError):
        quantum.real_feature_weights(
            frequencies, coefficients, data.integer_spectrum(1, p=2), False
        )


@pytest.mark.parametrize("n", [3, 4, 5, 6])
def test_dlp_permutation_and_expansion(n):
    info = quantum.dlp_permutation(n)
    perm = info["perm"]
    assert np.array_equal(np.sort(perm), np.arange(2**n))
    assert quantum.is_primitive_root(info["g"], info["q"])
    U = np.zeros((2**n, 2**n))
    U[perm, np.arange(2**n)] = 1.0
    assert np.allclose(U.T @ U, np.eye(2**n))
    signs = quantum.dlp_signs(perm)
    rng = np.random.default_rng(6)
    x = rng.uniform(0, 2 * np.pi, (50, n))
    direct = quantum.dlp_direct(x, perm, n)
    assert np.max(np.abs(direct - quantum.dlp_basis_functions(x, n) @ signs)) < 1e-12
    # Cosine expansion reproduces f too.
    cosine = quantum.dlp_cosine_coefficients(signs, n)
    masks = np.arange(2**n)
    products = np.array(
        [
            [np.prod(np.cos(xi[[(t >> i) & 1 == 1 for i in range(n)]])) for t in masks]
            for xi in x
        ]
    )
    assert np.max(np.abs(products @ cosine - direct)) < 1e-12


def test_observable_name_validation():
    with pytest.raises(ValueError):
        quantum.observable(2, "Q0")
