from __future__ import annotations

import numpy as np
import pytest
from lib import channel


def test_message_thresholds_match_eq17_by_hand():
    taus = channel.message_thresholds(np.array([0.8, 0.2]), 10.0, 1.0)
    assert taus == pytest.approx([0.1 / 0.6, 0.1 / 0.2])


def test_infeasible_or_unnormalised_allocations_raise():
    with pytest.raises(ValueError):
        channel.message_thresholds(np.array([0.5, 0.5]), 10.0, 1.0)
    with pytest.raises(ValueError):
        channel.message_thresholds(np.array([0.8, 0.3]), 10.0, 1.0)


def test_decode_thresholds_are_cumulative_maxima():
    nu = np.array([0.55, 0.3, 0.15])  # tau_1 is the largest
    u = channel.decode_thresholds("superposition_coding", 3, 50.0, 1.0, nu)
    assert np.all(np.diff(u) >= 0)
    assert u[0] == u[1] == u[2]


def test_single_message_and_ideal_schemes():
    single = channel.decode_thresholds("single_message", 3, 50.0, 2.0, None)
    assert single == pytest.approx([2.0 / 50.0] * 3)
    ideal = channel.decode_thresholds("ideal", 3, 50.0, 2.0, None)
    rng = np.random.default_rng(0)
    assert np.all(channel.sample_decoded_depths(ideal, 20, rng) == 3)


def test_unknown_scheme_rejected():
    with pytest.raises(ValueError):
        channel.decode_thresholds("bogus", 3, 50.0, 1.0, None)


def test_sampled_decoding_frequencies_match_exp_minus_threshold():
    thresholds = np.array([0.1, 0.5, 1.0])
    rng = np.random.default_rng(1)
    depths = channel.sample_decoded_depths(thresholds, 200_000, rng)
    for layer, u in enumerate(thresholds, start=1):
        assert (depths >= layer).mean() == pytest.approx(np.exp(-u), abs=0.01)


@pytest.mark.parametrize("num_layers", [2, 3])
def test_solver_returns_feasible_allocation_better_than_references(num_layers):
    gamma_bar, u_prime = channel.db_to_linear(17.0), 1.0
    nu = channel.solve_power_allocation(num_layers, gamma_bar, u_prime)
    assert nu.sum() == pytest.approx(1.0)
    assert nu[0] > nu[-1]
    channel.message_thresholds(nu, gamma_bar, u_prime)  # feasible
    best = channel.power_allocation_objective(nu, gamma_bar, u_prime)
    for ratio in (4.0, 8.0, 16.0):
        reference = ratio ** (-np.arange(num_layers, dtype=float))
        reference = reference / reference.sum()
        assert (
            best
            <= channel.power_allocation_objective(reference, gamma_bar, u_prime) + 1e-9
        )


def test_decoding_probabilities_never_increase_with_depth():
    nu = channel.solve_power_allocation(3, channel.db_to_linear(17.0), 1.0)
    u = channel.decode_thresholds(
        "superposition_coding", 3, channel.db_to_linear(17.0), 1.0, nu
    )
    p = channel.decoding_probabilities(u)
    assert np.all(np.diff(p) <= 1e-12)
