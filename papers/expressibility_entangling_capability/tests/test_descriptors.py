"""Descriptor estimators against analytic values from the paper."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch
from lib.descriptors import (
    entanglement_power_variant,
    expressibility,
    haar_fidelity_bin_log_masses,
    haar_fidelity_bin_masses,
    meyer_wallach,
    meyer_wallach_haar_mean,
    meyer_wallach_wedge,
    welch_bounds,
)
from lib.statevector import haar_random_states


@pytest.mark.parametrize("dimension", [2, 16, 64, 256])
def test_haar_bin_masses_are_a_distribution(dimension):
    masses = haar_fidelity_bin_masses(dimension, 75, "bin_integral")
    assert np.isclose(masses.sum(), 1.0)
    log_masses = haar_fidelity_bin_log_masses(dimension, 75, "bin_integral")
    assert np.all(np.isfinite(log_masses))
    # Last bin [74/75, 1): mass (1/75)^(N - 1), far below double-precision range at N = 256.
    assert log_masses[-1] == pytest.approx((dimension - 1) * np.log(1 / 75))


def test_high_fidelity_samples_stay_finite_at_eight_qubits():
    divergence, _ = expressibility(np.full(100, 0.99), 256, 75, "bin_integral")
    assert np.isfinite(divergence)
    assert divergence == pytest.approx(-255 * np.log(1 / 75))


def test_idle_circuit_hits_the_upper_bound():
    # Sec. II A: an always-identical state gives (N - 1) ln(n_bin) = ln 75 at N = 2.
    divergence, _ = expressibility(np.ones(1000), 2, 75, "bin_integral")
    assert math.isclose(divergence, math.log(75), rel_tol=1e-12)


def test_meyer_wallach_extremes_and_wedge_definition():
    product = torch.zeros((1, 16), dtype=torch.complex128)
    product[0, 0] = 1.0
    ghz = torch.zeros((1, 16), dtype=torch.complex128)
    ghz[0, 0] = ghz[0, 15] = 1 / math.sqrt(2)
    assert meyer_wallach(product, 4).item() == pytest.approx(0.0, abs=1e-12)
    assert meyer_wallach(ghz, 4).item() == pytest.approx(1.0, abs=1e-12)

    generator = torch.Generator().manual_seed(1)
    states = haar_random_states(4, 8, generator, torch.float64, "cpu")
    fast = meyer_wallach(states, 4).numpy()
    reference = [meyer_wallach_wedge(state, 4) for state in states.numpy()]
    np.testing.assert_allclose(fast, reference, atol=1e-12)


def test_power_variant_reduces_to_meyer_wallach_and_keeps_anchors():
    generator = torch.Generator().manual_seed(2)
    states = haar_random_states(4, 16, generator, torch.float64, "cpu")
    np.testing.assert_allclose(
        entanglement_power_variant(states, 4, 1.0).numpy(),
        meyer_wallach(states, 4).numpy(),
        atol=1e-12,
    )
    # One Bell pair on qubits 0-1 plus |00>: linear entropies (1, 1, 0, 0).
    bell = torch.zeros((1, 16), dtype=torch.complex128)
    bell[0, 0] = bell[0, 12] = 1 / math.sqrt(2)
    # sqrt of a ~1e-16 round-off linear entropy on the product qubits contributes ~1e-8.
    assert entanglement_power_variant(bell, 4, 0.5).item() == pytest.approx(
        0.5, abs=1e-7
    )
    assert meyer_wallach(bell, 4).item() == pytest.approx(0.5, abs=1e-12)
    # Partial entanglement separates the variants: cos(a)|0000> + sin(a)|1100>.
    partial = torch.zeros((1, 16), dtype=torch.complex128)
    partial[0, 0], partial[0, 12] = math.cos(0.3), math.sin(0.3)
    linear_entropy = 2 * (1 - (math.cos(0.3) ** 4 + math.sin(0.3) ** 4))
    assert entanglement_power_variant(partial, 4, 0.5).item() == pytest.approx(
        math.sqrt(linear_entropy) / 2
    )
    assert meyer_wallach(partial, 4).item() == pytest.approx(linear_entropy / 2)


def test_haar_states_reproduce_analytic_references():
    generator = torch.Generator().manual_seed(2)
    states = haar_random_states(4, 20000, generator, torch.float64, "cpu")
    q_mean = meyer_wallach(states, 4).mean().item()
    assert q_mean == pytest.approx(meyer_wallach_haar_mean(16), abs=0.005)
    fidelities = (
        torch.sum(states[0::2].conj() * states[1::2], dim=1).abs() ** 2
    ).numpy()
    assert np.mean(fidelities) == pytest.approx(welch_bounds(16, 1)[0], rel=0.03)
    divergence, _ = expressibility(fidelities, 16, 75, "bin_integral")
    assert divergence < 0.01


def test_unknown_haar_reference_fails():
    with pytest.raises(ValueError, match="Unknown Haar reference"):
        haar_fidelity_bin_masses(16, 75, "sampled")
