"""Focused numerical tests of the oracle and the paper's formulas (E1-E3)."""

from __future__ import annotations

from itertools import product

import numpy as np
import pytest
from adaptive_linear_optics_qml.lib.adaptive import (
    AdaptiveInterferometer,
    simulate_branches,
)
from adaptive_linear_optics_qml.lib.fock import (
    apply_interferometer,
    fock_basis,
    inner_product,
    squared_norm,
)
from adaptive_linear_optics_qml.lib.formulas import (
    eq34_term_count,
    final_probability,
    inner_product_eq34,
    inner_product_lemma1,
    lemma1_term_count,
    overlap_amplitude_k0,
    probability_k0,
    probability_term_count,
)

TOLERANCE = 1e-10


def test_fock_basis_size_matches_binomial():
    from math import comb

    for m, n in product(range(1, 6), range(0, 5)):
        assert len(fock_basis(m, n)) == comb(m + n - 1, n)


def test_oracle_matches_perceval_slos_convention():
    perceval = pytest.importorskip("perceval")
    device = AdaptiveInterferometer(4, 2, 0, seed=3)
    unitary = device.stage_unitary(0, ())
    ours = apply_interferometer({device.input_state: 1.0}, unitary)
    processor = perceval.Processor("SLOS", perceval.Unitary(perceval.Matrix(unitary)))
    processor.with_input(perceval.BasicState([1, 1, 0, 0]))
    processor.min_detected_photons_filter(0)
    reference = {
        tuple(state): float(p) for state, p in processor.probs()["results"].items()
    }
    for outcome in fock_basis(4, 2):
        assert (
            abs(abs(ours.get(outcome, 0.0)) ** 2 - reference.get(outcome, 0.0)) < 1e-12
        )


def test_representation_is_a_homomorphism():
    first = AdaptiveInterferometer(4, 3, 0, seed=1).stage_unitary(0, ())
    second = AdaptiveInterferometer(4, 3, 0, seed=2).stage_unitary(0, ())
    start = {(1, 1, 1, 0): 1.0}
    sequential = apply_interferometer(apply_interferometer(start, first), second)
    combined = apply_interferometer(start, second @ first)
    for outcome in fock_basis(4, 3):
        assert (
            abs(sequential.get(outcome, 0.0) - combined.get(outcome, 0.0)) < TOLERANCE
        )


@pytest.mark.parametrize("m,n,k", [(4, 2, 1), (5, 3, 2), (5, 3, 3)])
def test_branch_probabilities_sum_to_one(m, n, k):
    branches = simulate_branches(AdaptiveInterferometer(m, n, k, seed=7))
    assert (
        abs(sum(squared_norm(state) for state in branches.values()) - 1.0) < TOLERANCE
    )


def test_identity_stages_reduce_to_boson_sampling_marginals():
    def identity(stage, prefix, dimension):
        return np.eye(dimension)

    device = AdaptiveInterferometer(5, 3, 2, seed=4, stage_factory=identity)
    unitary = device.stage_unitary(0, ())
    for detected in range(4):
        for final_outcome in fock_basis(3, 3 - detected):
            expected = sum(
                probability_k0(unitary, 3, (*p, *final_outcome))
                for p in fock_basis(2, detected)
            )
            assert (
                abs(final_probability(device, final_outcome)[0] - expected) < TOLERANCE
            )


def test_eq26_and_eq31_match_oracle_k0():
    device_u = AdaptiveInterferometer(5, 3, 0, seed=11)
    device_v = AdaptiveInterferometer(5, 3, 0, seed=12)
    state_u = simulate_branches(device_u)[()]
    state_v = simulate_branches(device_v)[()]
    unitary_u, unitary_v = device_u.stage_unitary(0, ()), device_v.stage_unitary(0, ())
    for outcome in fock_basis(5, 3):
        assert (
            abs(
                abs(state_u.get(outcome, 0.0)) ** 2
                - probability_k0(unitary_u, 3, outcome)
            )
            < TOLERANCE
        )
    assert (
        abs(
            inner_product(state_u, state_v)
            - overlap_amplitude_k0(unitary_u, unitary_v, 3)
        )
        < TOLERANCE
    )


@pytest.mark.parametrize("m,n,k", [(5, 3, 1), (6, 3, 2), (6, 4, 3)])
def test_eq28_matches_oracle(m, n, k):
    device = AdaptiveInterferometer(m, n, k, seed=21)
    branches = simulate_branches(device)
    for detected in range(n + 1):
        for final_outcome in fock_basis(m - k, n - detected):
            oracle = sum(
                abs(state.get(final_outcome, 0.0)) ** 2
                for outcome, state in branches.items()
                if sum(outcome) == detected
            )
            value, terms = final_probability(device, final_outcome)
            assert terms == probability_term_count(k, detected)
            assert abs(oracle - value) < TOLERANCE


@pytest.mark.parametrize("m,n,k", [(5, 3, 1), (6, 3, 2), (6, 4, 2)])
def test_eq34_and_lemma1_match_oracle(m, n, k):
    device_u = AdaptiveInterferometer(m, n, k, seed=31)
    device_v = AdaptiveInterferometer(m, n, k, seed=32)
    branches_u, branches_v = simulate_branches(device_u), simulate_branches(device_v)
    for detected in range(n + 1):
        outcomes = fock_basis(k, detected)
        for p, q in product(outcomes, outcomes):
            oracle = inner_product(branches_u.get(p, {}), branches_v.get(q, {}))
            eq34_value, eq34_terms = inner_product_eq34(device_u, device_v, p, q)
            lemma1_value, lemma1_terms = inner_product_lemma1(device_u, device_v, p, q)
            assert eq34_terms == eq34_term_count(m, n, k, detected)
            assert lemma1_terms == lemma1_term_count(n, detected)
            assert abs(oracle - eq34_value) < TOLERANCE
            assert abs(oracle - lemma1_value) < TOLERANCE


def test_inner_product_vanishes_for_different_photon_numbers():
    device_u = AdaptiveInterferometer(5, 3, 2, seed=1)
    device_v = AdaptiveInterferometer(5, 3, 2, seed=2)
    assert inner_product_lemma1(device_u, device_v, (1, 0), (1, 1)) == (0.0, 0)
