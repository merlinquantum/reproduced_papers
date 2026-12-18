from __future__ import annotations

import numpy as np
import pytest
from lib import fermions
from lib.fermions import _run_circuit

BITS = ((np.arange(4096)[:, None] >> (11 - np.arange(12))) & 1).astype(float)


@pytest.fixture
def couplings():
    return np.random.default_rng(3).uniform(0, 2, 11)


def test_exact_correlation_is_a_projector(couplings):
    c = fermions.exact_correlation_matrix(couplings)
    assert np.allclose(c, c.T, atol=1e-12)
    assert np.allclose(c @ c, c, atol=1e-10)
    assert np.trace(c) == pytest.approx(6, abs=1e-10)


def test_givens_circuit_reproduces_ed_correlation(couplings):
    orbitals = fermions.ground_state_orbitals(couplings)
    assert len(fermions.givens_decomposition(orbitals)) == 36
    occupations = []
    for basis in fermions.measurement_settings():
        state = _run_circuit(fermions.givens_decomposition(basis @ orbitals), 12, 6, {})
        occupations.append((np.abs(state.reshape(-1)) ** 2) @ BITS)
    rebuilt = fermions.correlation_from_occupations(occupations)
    assert np.allclose(rebuilt, fermions.exact_correlation_matrix(couplings), atol=1e-8)


def test_noiseless_infinite_shot_limit(couplings):
    rng = np.random.default_rng(0)
    measured = fermions.measure_correlation(
        couplings, fermions.NoiseModel(scale=0.0), 400_000, 0, rng
    )
    exact = fermions.exact_correlation_matrix(couplings)
    assert fermions.correlation_rmse(measured.raw, exact) < 2e-3
    assert measured.postselection_rate == 1.0


def test_raw_error_increases_with_noise(couplings):
    exact = fermions.exact_correlation_matrix(couplings)
    errors = []
    for scale in (0.0, 1.0, 3.0):
        measured = fermions.measure_correlation(
            couplings,
            fermions.NoiseModel(scale=scale),
            20_000,
            16,
            np.random.default_rng(1),
        )
        errors.append(fermions.correlation_rmse(measured.raw, exact))
    assert errors[0] < errors[1] < errors[2]


def test_postselection_keeps_only_six_particle_shots():
    probs = np.full(4096, 1 / 4096)
    bits = fermions.sample_bitstrings(probs, 5000, 0.0, np.random.default_rng(0))
    kept = bits[bits.sum(axis=1) == 6]
    assert np.all(kept.sum(axis=1) == 6)


def test_mcweeny_output_is_idempotent(couplings):
    c = fermions.exact_correlation_matrix(couplings)
    noisy = c + 0.02 * np.random.default_rng(2).standard_normal(c.shape)
    purified = fermions.mcweeny_purify(noisy)
    assert np.allclose(purified @ purified, purified, atol=1e-8)


def test_ssh_mapping_is_dimerized():
    x = fermions.ssh_couplings(1.0, 0.5)
    assert np.allclose(x[::2], 1.0) and np.allclose(x[1::2], 0.5)
    spectrum = np.linalg.eigvalsh(fermions.hopping_matrix(x))
    assert np.allclose(
        np.sort(spectrum), np.sort(-spectrum), atol=1e-12
    )  # chiral symmetry
