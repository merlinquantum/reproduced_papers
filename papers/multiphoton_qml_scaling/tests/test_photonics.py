from __future__ import annotations

import itertools

import numpy as np
import perceval as pcvl
import pytest
import torch
from common import PROJECT_DIR  # noqa: F401  (puts the repo root on sys.path)
from multiphoton_qml_scaling.lib.photonics import (
    clements_mode_pairs,
    fock_amplitudes,
    fock_basis,
    haar_unitary,
    mzi_mesh_unitary,
    permanent,
)


def brute_force_permanent(matrix: np.ndarray) -> complex:
    n = matrix.shape[0]
    return sum(
        np.prod([matrix[i, p[i]] for i in range(n)])
        for p in itertools.permutations(range(n))
    )


def test_permanent_matches_brute_force():
    rng = np.random.default_rng(0)
    for n in (1, 2, 3, 4):
        matrix = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
        assert np.isclose(
            permanent(torch.as_tensor(matrix)).item(), brute_force_permanent(matrix)
        )


@pytest.mark.parametrize("input_occupation", [(1, 0, 1, 0), (1, 1, 1, 0), (2, 0, 1, 0)])
def test_amplitudes_match_perceval_slos(input_occupation):
    unitary = haar_unitary(4, np.random.default_rng(1))
    backend = pcvl.BackendFactory.get_backend("SLOS")
    backend.set_circuit(pcvl.Unitary(pcvl.Matrix(unitary)))
    backend.set_input_state(pcvl.BasicState(list(input_occupation)))
    basis = fock_basis(4, sum(input_occupation), bunching=True)
    ours = fock_amplitudes(torch.as_tensor(unitary), input_occupation, basis).numpy()
    theirs = np.array([backend.prob_amplitude(pcvl.BasicState(list(o))) for o in basis])
    np.testing.assert_allclose(ours, theirs, atol=1e-12)
    assert np.isclose((np.abs(ours) ** 2).sum(), 1.0)


def test_mesh_is_unitary_and_matches_authors_mzi_formula():
    theta = torch.tensor([0.3, 1.1])
    phi = torch.tensor([0.7, -0.4])
    unitary = mzi_mesh_unitary(3, [(0, 1), (1, 2)], theta, phi)
    assert torch.allclose(
        unitary @ unitary.conj().T, torch.eye(3, dtype=unitary.dtype), atol=1e-12
    )

    def authors_mzi(t, p, a, b, m=3):
        matrix = np.eye(m, dtype=complex)
        f = 1j * np.exp(1j * t / 2)
        matrix[a, a] = np.exp(1j * p) * np.sin(t / 2) * f
        matrix[a, b] = np.cos(t / 2) * f
        matrix[b, a] = np.exp(1j * p) * np.cos(t / 2) * f
        matrix[b, b] = -np.sin(t / 2) * f
        return matrix

    expected = authors_mzi(1.1, -0.4, 1, 2) @ authors_mzi(0.3, 0.7, 0, 1)
    np.testing.assert_allclose(unitary.numpy(), expected, atol=1e-12)


def test_hong_ou_mandel_dip_on_balanced_mzi():
    balanced = mzi_mesh_unitary(
        2, [(0, 1)], torch.tensor([np.pi / 2]), torch.tensor([0.0])
    )
    basis = fock_basis(2, 2, bunching=True)
    probabilities = fock_amplitudes(balanced, (1, 1), basis).abs() ** 2
    assert probabilities[basis.index((1, 1))].item() < 1e-12


def test_clements_mesh_size():
    for m in (4, 5, 6):
        assert len(clements_mode_pairs(m)) == m * (m - 1) // 2
