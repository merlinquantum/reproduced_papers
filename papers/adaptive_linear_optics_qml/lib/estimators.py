"""Sampling estimators: the Gurvits permanent estimator (App. B, Lemma 2) and
shot-based quantum procedures (Sec. 3.2, Algorithm 1).

Quantum procedures are simulated by sampling from exact output distributions
obtained with the brute-force oracle (`lib.adaptive.simulate_branches`). So the
estimators see only the outcome statistics a device would produce.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .adaptive import AdaptiveInterferometer, simulate_branches
from .fock import FockState, apply_interferometer, inner_product, squared_norm


def gurvits_permanent_estimate(
    matrix: np.ndarray,
    num_samples: int,
    rng: np.random.Generator,
    chunk_size: int = 65536,
) -> complex:
    """Gurvits / Glynn estimator of Per(A) (Lemma 2, ref. [53]).

    Draws x uniformly from {-1, +1}^n and averages
    ``prod_j x_j * prod_i (A x)_i``. The average is unbiased, and each sample
    is bounded by ``||A||^n``, so additive error eps * ||A||^n needs
    O(1/eps^2) samples.

    Parameters
    ----------
    matrix : numpy.ndarray
        Square complex matrix A.
    num_samples : int
        Number of random sign vectors.
    rng : numpy.random.Generator
        Random generator.
    chunk_size : int
        Samples drawn per vectorised chunk. Default value is 65536.

    Returns
    -------
    complex
        The sample mean.
    """
    size = matrix.shape[0]
    if size == 0:
        return 1.0 + 0.0j
    total = 0.0 + 0.0j
    remaining = num_samples
    while remaining > 0:
        batch = min(chunk_size, remaining)
        signs = rng.choice(np.array([-1.0, 1.0]), size=(batch, size))
        values = np.prod(signs, axis=1) * np.prod(signs @ matrix.T, axis=1)
        total += values.sum()
        remaining -= batch
    return total / num_samples


def final_outcome_distribution(
    device: AdaptiveInterferometer,
) -> dict[tuple[int, ...], float]:
    """Exact Pr_final[s] from the brute-force oracle (marginal over p)."""
    distribution: dict[tuple[int, ...], float] = {}
    for branch_state in simulate_branches(device).values():
        for final_outcome, amplitude in branch_state.items():
            distribution[final_outcome] = (
                distribution.get(final_outcome, 0.0) + abs(amplitude) ** 2
            )
    return distribution


def estimate_probability_by_sampling(
    distribution: dict[tuple[int, ...], float],
    target_outcome: tuple[int, ...],
    num_shots: int,
    rng: np.random.Generator,
) -> float:
    """Shot-based probability estimation (Sec. 2.2): frequency of the target.

    Only the final outcomes are recorded, as for circuits with adaptive
    measurements (Sec. 3.2).
    """
    target_probability = distribution.get(target_outcome, 0.0)
    hits = rng.binomial(num_shots, min(max(target_probability, 0.0), 1.0))
    return hits / num_shots


@dataclass(frozen=True)
class Algorithm1Result:
    """Outcome of one simulated run of Algorithm 1."""

    estimate: float
    post_selected_runs: int
    total_runs: int


def _swap_test_success_probability(
    branch_state: FockState,
    branch_norm_squared: float,
    test_device: AdaptiveInterferometer,
    test_outcome: tuple[int, ...],
) -> float:
    """Probability that ``U^{q dagger}`` on ``|q> (x) |chi>`` outputs ``|t>``.

    ``|chi>`` is the normalised post-measurement state for the branch. The
    second pass is simulated directly in Fock space with the oracle, with no
    use of Eq. 17.
    """
    normalised = {
        occupation: amplitude / np.sqrt(branch_norm_squared)
        for occupation, amplitude in branch_state.items()
    }
    combined = {
        (*test_outcome, *occupation): amplitude
        for occupation, amplitude in normalised.items()
    }
    inverse = test_device.unitary_for_outcome(test_outcome).conj().T
    output = apply_interferometer(combined, inverse)
    return abs(output.get(test_device.input_state, 0.0)) ** 2


def algorithm1_success_probabilities(
    device_u: AdaptiveInterferometer,
    device_v: AdaptiveInterferometer,
    outcome_p: tuple[int, ...],
    outcome_q: tuple[int, ...],
) -> dict[str, float | bool]:
    """Exact quantities that govern Algorithm 1.

    Two forms are covered (Sec. 3.2):

    - single device (``device_v is device_u``): Algorithm 1 as printed. A run
      with outcome p continues with U^{q dagger} on |q>|chi>; a run with
      outcome q continues with U^{p dagger} on |p>|chi>.
    - two devices: the variant "when |phi> and |psi> are output states of two
      different adaptive interferometers", as used by the kernel (Algorithms
      4-5). Runs of U with outcome p continue with V^{q dagger} on |q>|chi>.

    Returns
    -------
    dict
        ``prob_p`` (Pr_adap[p] under U), ``prob_q`` (Pr_adap[q] under V),
        ``success_given_p``, ``success_given_q`` (single device only, else
        NaN), ``normalised_overlap`` (Eq. 39, from the oracle),
        ``symmetric`` (True for the single-device form) and ``same_outcome``.
    """
    symmetric = device_v is device_u
    branches_u = simulate_branches(device_u)
    branches_v = branches_u if symmetric else simulate_branches(device_v)
    if outcome_p not in branches_u or outcome_q not in branches_v:
        raise ValueError("Both outcomes need nonzero probability")
    prob_p = squared_norm(branches_u[outcome_p])
    prob_q = squared_norm(branches_v[outcome_q])
    overlap = abs(inner_product(branches_u[outcome_p], branches_v[outcome_q])) ** 2 / (
        prob_p * prob_q
    )
    success_given_q = (
        _swap_test_success_probability(
            branches_v[outcome_q], prob_q, device_u, outcome_p
        )
        if symmetric
        else float("nan")
    )
    return {
        "prob_p": prob_p,
        "prob_q": prob_q,
        "success_given_p": _swap_test_success_probability(
            branches_u[outcome_p], prob_p, device_v, outcome_q
        ),
        "success_given_q": success_given_q,
        "normalised_overlap": overlap,
        "symmetric": symmetric,
        "same_outcome": symmetric and outcome_p == outcome_q,
    }


def algorithm1_expectation(exact: dict[str, float | bool]) -> float:
    """Expected value of the Algorithm 1 estimate cover / T, from exact quantities."""
    if not exact["symmetric"] or exact["same_outcome"]:
        return float(exact["success_given_p"])
    prob_p, prob_q = float(exact["prob_p"]), float(exact["prob_q"])
    return (prob_p * exact["success_given_p"] + prob_q * exact["success_given_q"]) / (
        prob_p + prob_q
    )


def run_algorithm1(
    exact: dict[str, float | bool], num_post_selected: int, rng: np.random.Generator
) -> Algorithm1Result:
    """Simulate Algorithm 1 (Sec. 3.2) with T post-selected runs.

    In the single-device form, each run of U yields outcome p (probability
    prob_p), q (prob_q) or anything else, and runs with p or q count toward
    ``csp``. In the two-device form, only outcome p of U is accepted. Each
    accepted run whose second pass outputs |t> increments ``cover``. The
    algorithm returns cover / T.

    Parameters
    ----------
    exact : dict
        Output of ``algorithm1_success_probabilities``.
    num_post_selected : int
        T, the number of post-selected runs (the paper's "number of shots").
    rng : numpy.random.Generator
        Random generator.
    """
    prob_p = float(exact["prob_p"])
    accept_both = bool(exact["symmetric"]) and not bool(exact["same_outcome"])
    accept = prob_p + float(exact["prob_q"]) if accept_both else prob_p
    total_runs = num_post_selected + int(
        rng.negative_binomial(num_post_selected, accept)
    )
    from_p = (
        int(rng.binomial(num_post_selected, prob_p / accept))
        if accept_both
        else num_post_selected
    )
    from_q = num_post_selected - from_p
    successes = int(rng.binomial(from_p, float(exact["success_given_p"])))
    if from_q:
        successes += int(rng.binomial(from_q, float(exact["success_given_q"])))
    return Algorithm1Result(
        estimate=successes / num_post_selected,
        post_selected_runs=num_post_selected,
        total_runs=total_runs,
    )
