"""Experiments E1-E7 of the reproduction plan (LOG.md, Experiment Inventory).

Every experiment is evaluation only, with no training. Each one returns a JSON-ready
dict ``{"records": [...], "summary": {...}}`` and reports progress through
``progress(done, total, record)`` after each natural unit (a grid point and
seed).
"""

from __future__ import annotations

import time
from collections.abc import Callable
from itertools import product
from math import comb, log2
from statistics import median

import numpy as np

from . import adaptive_merlin
from .adaptive import AdaptiveInterferometer, adaptive_outcome_count, simulate_branches
from .data import build_dataloader
from .estimators import (
    algorithm1_expectation,
    algorithm1_success_probabilities,
    gurvits_permanent_estimate,
    run_algorithm1,
)
from .fock import fock_basis, inner_product, squared_norm
from .formulas import (
    eq34_term_count,
    final_probability,
    inner_product_eq34,
    inner_product_lemma1,
    joint_probability,
    lemma1_term_count,
    normalised_overlap,
    overlap_amplitude_k0,
    probability_k0,
    probability_term_count,
)
from .permanents import permanent, repeated_submatrix

Progress = Callable[[int, int, dict], None]


def _random_occupation(
    num_modes: int, num_photons: int, rng: np.random.Generator
) -> tuple[int, ...]:
    """Place photons uniformly at random into modes (multinomial occupation)."""
    if num_modes == 0:
        return ()
    counts = np.bincount(
        rng.integers(0, num_modes, size=num_photons), minlength=num_modes
    )
    return tuple(int(count) for count in counts)


def _time_call(function: Callable[[], object], repeats: int) -> tuple[float, object]:
    """Run once to warm up, then return the median wall-clock of ``repeats`` calls."""
    result = function()
    durations = []
    for _ in range(repeats):
        start = time.perf_counter()
        function()
        durations.append(time.perf_counter() - start)
    return median(durations), result


# --------------------------------------------------------------------------- E1-E3
def run_identities(cfg: dict, progress: Progress) -> dict:
    """E1-E3: compare Eqs. 26-28, 31, 34, 35 and 39 with the brute-force oracle.

    Each (m, n, k, seed) instance checks:
    - k = 0 (E2): Eq. 26 for every s, and Eq. 31 for <phi|psi> of U and V.
    - Every k (E1): Eq. 27 for every (p, s) and Eq. 28 for every s.
    - k >= 1 (E3): Eq. 34 and Lemma 1 for every pair (p, q) with |p| = |q|,
      and Eq. 39 for pairs where both outcomes have probability > 1e-12.
    """
    tolerance = float(cfg["identities"]["tolerance"])
    batches = list(build_dataloader(cfg, split="instances"))
    total = sum(len(pairs) for _, pairs in batches)
    records: list[dict] = []
    done = 0
    for _, pairs in batches:
        for pair in pairs:
            started = time.perf_counter()
            device_u, device_v = pair.device_u, pair.device_v
            m, n, k = pair.num_modes, pair.num_photons, pair.num_adaptive
            branches_u = simulate_branches(device_u)
            branches_v = simulate_branches(device_v)
            record: dict = {"m": m, "n": n, "k": k, "seed": pair.seed}
            record["normalisation_error"] = abs(
                sum(squared_norm(state) for state in branches_u.values()) - 1.0
            )

            if k == 0:
                unitary_u = device_u.stage_unitary(0, ())
                unitary_v = device_v.stage_unitary(0, ())
                state_u, state_v = branches_u[()], branches_v[()]
                record["eq26_max_abs_error"] = max(
                    abs(abs(state_u.get(s, 0.0)) ** 2 - probability_k0(unitary_u, n, s))
                    for s in fock_basis(m, n)
                )
                oracle_overlap = inner_product(state_u, state_v)
                record["eq31_abs_error"] = abs(
                    oracle_overlap - overlap_amplitude_k0(unitary_u, unitary_v, n)
                )

            eq27_error = 0.0
            eq28_error = 0.0
            for detected in range(n + 1):
                adaptive_outcomes = fock_basis(k, detected)
                for s in fock_basis(m - k, n - detected):
                    oracle_marginal = 0.0
                    for p in adaptive_outcomes:
                        oracle_joint = abs(branches_u.get(p, {}).get(s, 0.0)) ** 2
                        oracle_marginal += oracle_joint
                        eq27_error = max(
                            eq27_error,
                            abs(oracle_joint - joint_probability(device_u, p, s)),
                        )
                    eq28_value, _ = final_probability(device_u, s)
                    eq28_error = max(eq28_error, abs(oracle_marginal - eq28_value))
            record["eq27_max_abs_error"] = eq27_error
            record["eq28_max_abs_error"] = eq28_error

            if k >= 1:
                eq34_error = lemma1_error = eq39_error = 0.0
                pairs_checked = 0
                for detected in range(n + 1):
                    outcomes = fock_basis(k, detected)
                    for p, q in product(outcomes, outcomes):
                        state_p = branches_u.get(p, {})
                        state_q = branches_v.get(q, {})
                        oracle_value = inner_product(state_p, state_q)
                        eq34_value, _ = inner_product_eq34(device_u, device_v, p, q)
                        lemma1_value, _ = inner_product_lemma1(device_u, device_v, p, q)
                        eq34_error = max(eq34_error, abs(oracle_value - eq34_value))
                        lemma1_error = max(
                            lemma1_error, abs(oracle_value - lemma1_value)
                        )
                        norm_p, norm_q = squared_norm(state_p), squared_norm(state_q)
                        if norm_p > 1e-12 and norm_q > 1e-12:
                            eq39_error = max(
                                eq39_error,
                                abs(
                                    normalised_overlap(oracle_value, norm_p, norm_q)
                                    - normalised_overlap(lemma1_value, norm_p, norm_q)
                                ),
                            )
                        pairs_checked += 1
                record.update(
                    eq34_max_abs_error=eq34_error,
                    lemma1_max_abs_error=lemma1_error,
                    eq39_max_abs_error=eq39_error,
                    outcome_pairs_checked=pairs_checked,
                )

            error_keys = [key for key in record if key.endswith("_error")]
            for key in error_keys:
                record[key] = float(record[key])
            record["max_error"] = max(record[key] for key in error_keys)
            record["passed"] = record["max_error"] <= tolerance
            record["elapsed_seconds"] = time.perf_counter() - started
            records.append(record)
            done += 1
            progress(done, total, record)

    error_keys = sorted(
        {
            key
            for record in records
            for key in record
            if key.endswith("_error") and key != "max_error"
        }
    )
    summary = {
        "tolerance": tolerance,
        "instances": len(records),
        "all_passed": all(record["passed"] for record in records),
        "max_error_by_check": {
            key: max(record[key] for record in records if key in record)
            for key in error_keys
        },
    }
    return {"records": records, "summary": summary}


# --------------------------------------------------------------------------- E4a
def run_scaling_probability(cfg: dict, progress: Progress) -> dict:
    """E4a: cost of Eq. 28 over a (k, r) grid at fixed (m, n) (Table 2)."""
    settings = cfg["scaling_probability"]
    num_modes, num_photons = int(settings["m"]), int(settings["n"])
    k_values = [int(value) for value in settings["k_values"]]
    r_values = [int(value) for value in settings["r_values"]]
    seeds = [int(seed) for seed in cfg["instances"]["seeds"]]
    repeats = int(settings["timing_repeats"])
    max_terms = int(settings["max_timed_terms"])
    points = [(k, r) for k, r in product(k_values, r_values) if r <= num_photons]
    total = len(points) * len(seeds)
    records: list[dict] = []
    done = 0
    for (k, r), seed in product(points, seeds):
        terms = probability_term_count(k, r)
        record = {
            "m": num_modes,
            "n": num_photons,
            "k": k,
            "r": r,
            "seed": seed,
            "terms": terms,
        }
        if terms <= max_terms:
            device = AdaptiveInterferometer(num_modes, num_photons, k, seed)
            rng = np.random.default_rng([seed, k, r])
            outcome = _random_occupation(num_modes - k, num_photons - r, rng)
            seconds, (probability, counted) = _time_call(
                lambda device=device, outcome=outcome: final_probability(
                    device, outcome
                ),
                repeats,
            )
            if counted != terms:
                raise RuntimeError(f"Eq. 28 summed {counted} terms; expected {terms}")
            record.update(timed=True, seconds=seconds, probability=probability)
        else:
            record.update(timed=False, seconds=None, probability=None)
        records.append(record)
        done += 1
        progress(done, total, record)
    return {"records": records, "summary": {"points": len(points), "seeds": len(seeds)}}


# --------------------------------------------------------------------------- E4b
def _overlap_timing_record(
    num_modes: int, num_photons: int, k: int, r: int, seed: int, settings: dict
) -> dict:
    repeats = int(settings["timing_repeats"])
    rng = np.random.default_rng([seed, num_photons, k, r])
    device_u = AdaptiveInterferometer(num_modes, num_photons, k, seed)
    device_v = AdaptiveInterferometer(num_modes, num_photons, k, seed + 1_000_003)
    outcome_p = _random_occupation(k, r, rng)
    outcome_q = _random_occupation(k, r, rng)
    record = {
        "m": num_modes,
        "n": num_photons,
        "k": k,
        "r": r,
        "seed": seed,
        "lemma1_terms": lemma1_term_count(num_photons, r),
        "eq34_terms": eq34_term_count(num_modes, num_photons, k, r),
    }
    for method, function, terms in (
        ("lemma1", inner_product_lemma1, record["lemma1_terms"]),
        ("eq34", inner_product_eq34, record["eq34_terms"]),
    ):
        if terms <= int(settings["max_timed_terms"]):
            seconds, (value, counted) = _time_call(
                lambda function=function: function(
                    device_u, device_v, outcome_p, outcome_q
                ),
                repeats,
            )
            if counted != terms:
                raise RuntimeError(f"{method} summed {counted} terms; expected {terms}")
            record[f"{method}_seconds"] = seconds
            record[f"{method}_value"] = [value.real, value.imag]
        else:
            record[f"{method}_seconds"] = None
            record[f"{method}_value"] = None
    if record["lemma1_value"] is not None and record["eq34_value"] is not None:
        record["lemma1_vs_eq34_abs_diff"] = float(
            abs(complex(*record["lemma1_value"]) - complex(*record["eq34_value"]))
        )
    return record


def run_scaling_overlap(cfg: dict, progress: Progress) -> dict:
    """E4b: cost of Lemma 1 and of Eq. 34 versus (n, r) and versus k (Tables 3-4)."""
    settings = cfg["scaling_overlap"]
    seeds = [int(seed) for seed in cfg["instances"]["seeds"]]
    nr_sweep = settings["photon_sweep"]
    k_sweep = settings["adaptive_sweep"]
    nr_points = [
        (int(nr_sweep["mode_factor"]) * n, n, int(nr_sweep["k"]), r)
        for n in nr_sweep["n_values"]
        for r in range(0, n + 1)
    ]
    k_points = [
        (int(k_sweep["m"]), int(k_sweep["n"]), int(k), int(k_sweep["r"]))
        for k in k_sweep["k_values"]
    ]
    points = [("photon_sweep", *point) for point in nr_points] + [
        ("adaptive_sweep", *point) for point in k_points
    ]
    total = len(points) * len(seeds)
    records: list[dict] = []
    done = 0
    for (sweep, m, n, k, r), seed in product(points, seeds):
        record = {"sweep": sweep, **_overlap_timing_record(m, n, k, r, seed, settings)}
        records.append(record)
        done += 1
        progress(done, total, record)
    diffs = [
        record["lemma1_vs_eq34_abs_diff"]
        for record in records
        if "lemma1_vs_eq34_abs_diff" in record
    ]
    summary = {
        "points": len(points),
        "seeds": len(seeds),
        "max_lemma1_vs_eq34_abs_diff": max(diffs) if diffs else None,
    }
    return {"records": records, "summary": summary}


# --------------------------------------------------------------------------- E5
def run_adaptive_outcomes(cfg: dict, progress: Progress) -> dict:
    """E5: adaptive-outcome counts (Eq. 16) and their probability concentration."""
    batches = list(build_dataloader(cfg, split="instances"))
    total = sum(len(pairs) for _, pairs in batches)
    records: list[dict] = []
    done = 0
    for _, pairs in batches:
        for pair in pairs:
            branches = simulate_branches(pair.device_u)
            probabilities = np.array(
                [squared_norm(state) for state in branches.values()]
            )
            detected = np.array([sum(outcome) for outcome in branches])
            n, k = pair.num_photons, pair.num_adaptive
            record = {
                "m": pair.num_modes,
                "n": n,
                "k": k,
                "seed": pair.seed,
                "outcome_count_eq16": adaptive_outcome_count(n, k),
                "outcome_count_nonzero": int(np.sum(probabilities > 1e-15)),
                "max_outcome_probability": float(probabilities.max()),
                "participation_ratio": float(1.0 / np.sum(probabilities**2)),
                "mean_detected_fraction": float(np.sum(probabilities * detected) / n)
                if n
                else 0.0,
                "detected_distribution": [
                    float(probabilities[detected == r].sum()) for r in range(n + 1)
                ],
            }
            records.append(record)
            done += 1
            progress(done, total, record)

    analytic = []
    for m in cfg["adaptive_outcomes"]["analytic_modes"]:
        m = int(m)
        scales = {"O(1)": 1, "O(log m)": max(1, round(log2(m))), "O(m)": m // 2}
        for (n_label, n), (k_label, k) in product(scales.items(), scales.items()):
            analytic.append(
                {
                    "m": m,
                    "n_scale": n_label,
                    "k_scale": k_label,
                    "n": n,
                    "k": k,
                    "quantum_outcomes_eq16": comb(n + k, n),
                    "lemma1_worst_terms": comb(n, n // 2) ** 2,
                    "probability_worst_terms": probability_term_count(k, n),
                }
            )
    return {
        "records": records,
        "analytic": analytic,
        "summary": {"instances": len(records)},
    }


# --------------------------------------------------------------------------- E6
def _best_outcome_pair(
    probabilities_u: dict[tuple[int, ...], float],
    probabilities_v: dict[tuple[int, ...], float],
    distinct: bool,
) -> tuple[tuple[int, ...], tuple[int, ...]] | None:
    """Pick the same-r pair (p, q) with the largest Pr_U[p] * Pr_V[q]."""
    best: tuple[float, tuple[int, ...], tuple[int, ...]] | None = None
    for p, q in product(probabilities_u, probabilities_v):
        if sum(p) != sum(q) or (distinct and p >= q):
            continue
        score = probabilities_u[p] * probabilities_v[q]
        if best is None or score > best[0]:
            best = (score, p, q)
    return None if best is None else (best[1], best[2])


def _algorithm1_record(
    pair, form: str, outcome_p, outcome_q, shot_values: list[int], repeats: int
) -> dict:
    device_v = pair.device_u if form == "single_device" else pair.device_v
    exact = algorithm1_success_probabilities(
        pair.device_u, device_v, outcome_p, outcome_q
    )
    expectation = algorithm1_expectation(exact)
    rng = np.random.default_rng([pair.seed, 6, 0 if form == "single_device" else 1])
    estimates = {
        str(shots): [run_algorithm1(exact, shots, rng).estimate for _ in range(repeats)]
        for shots in shot_values
    }
    return {
        "form": form,
        "m": pair.num_modes,
        "n": pair.num_photons,
        "k": pair.num_adaptive,
        "seed": pair.seed,
        "outcome_p": list(outcome_p),
        "outcome_q": list(outcome_q),
        **{
            key: float(exact[key])
            for key in (
                "prob_p",
                "prob_q",
                "success_given_p",
                "success_given_q",
                "normalised_overlap",
            )
        },
        "algorithm_expectation": expectation,
        "estimates": estimates,
        "mean_abs_error_vs_normalised_overlap": {
            shots: float(
                np.mean(np.abs(np.array(values) - exact["normalised_overlap"]))
            )
            for shots, values in estimates.items()
        },
        "mean_abs_error_vs_algorithm_expectation": {
            shots: float(np.mean(np.abs(np.array(values) - expectation)))
            for shots, values in estimates.items()
        },
    }


def run_algorithm1_shots(cfg: dict, progress: Progress) -> dict:
    """E6: Algorithm 1 estimate versus T, compared with exact targets.

    For every instance pair, the two-device form (kernel use) runs with the
    most probable same-r pair (p under U, q under V). The single-device form
    as printed runs with the most probable distinct same-r pair (p, q) of U,
    which exists only when k >= 2. With k = 1, |Phi_{1,r}| = 1, so p != q with
    |p| = |q| is impossible.
    """
    settings = cfg["algorithm1_shots"]
    shot_values = [int(value) for value in settings["shots"]]
    repeats = int(settings["repeats"])
    batches = list(build_dataloader(cfg, split="instances"))
    total = sum(len(pairs) for _, pairs in batches)
    records: list[dict] = []
    skipped_single_device = 0
    done = 0
    for _, pairs in batches:
        for pair in pairs:
            probabilities_u = {
                outcome: squared_norm(state)
                for outcome, state in simulate_branches(pair.device_u).items()
            }
            probabilities_v = {
                outcome: squared_norm(state)
                for outcome, state in simulate_branches(pair.device_v).items()
            }
            two_device_pair = _best_outcome_pair(
                probabilities_u, probabilities_v, distinct=False
            )
            records.append(
                _algorithm1_record(
                    pair, "two_device", *two_device_pair, shot_values, repeats
                )
            )
            single_device_pair = _best_outcome_pair(
                probabilities_u, probabilities_u, distinct=True
            )
            if single_device_pair is None:
                skipped_single_device += 1
            else:
                records.append(
                    _algorithm1_record(
                        pair, "single_device", *single_device_pair, shot_values, repeats
                    )
                )
            done += 1
            progress(done, total, records[-1])
    summary = {
        "instances": done,
        "records": len(records),
        "shots": shot_values,
        "single_device_skipped_no_distinct_pair": skipped_single_device,
    }
    return {"records": records, "summary": summary}


# --------------------------------------------------------------------------- E7
def run_gurvits(cfg: dict, progress: Progress) -> dict:
    """E7: Gurvits estimator error versus samples (Lemma 2), against Ryser."""
    settings = cfg["gurvits"]
    sizes = [int(value) for value in settings["sizes"]]
    sample_values = [int(value) for value in settings["samples"]]
    repeats = int(settings["repeats"])
    num_modes = int(settings["m"])
    seeds = [int(seed) for seed in cfg["instances"]["seeds"]]
    kinds = ("unitary_block", "repeated_rows")
    total = len(sizes) * len(seeds) * len(kinds)
    records: list[dict] = []
    done = 0
    for size, seed, kind in product(sizes, seeds, kinds):
        rng = np.random.default_rng([seed, size, kinds.index(kind)])
        unitary = AdaptiveInterferometer(num_modes, size, 0, seed).stage_unitary(0, ())
        if kind == "unitary_block":
            matrix = unitary[:size, :size]
        else:
            # Eq. 26 matrix U_{s,t}: rows repeated by a random outcome s.
            outcome = _random_occupation(num_modes, size, rng)
            matrix = repeated_submatrix(
                unitary, outcome, (1,) * size + (0,) * (num_modes - size)
            )
        exact = permanent(matrix)
        spectral_bound = float(np.linalg.norm(matrix, 2) ** size)
        errors = {
            str(samples): [
                abs(gurvits_permanent_estimate(matrix, samples, rng) - exact)
                for _ in range(repeats)
            ]
            for samples in sample_values
        }
        record = {
            "kind": kind,
            "size": size,
            "seed": seed,
            "exact_abs": abs(exact),
            "norm_bound": spectral_bound,
            "mean_abs_error": {
                key: float(np.mean(values)) for key, values in errors.items()
            },
            "scaled_error": {
                key: float(np.mean(values) * np.sqrt(int(key)) / spectral_bound)
                for key, values in errors.items()
            },
        }
        records.append(record)
        done += 1
        progress(done, total, record)
    return {"records": records, "summary": {"instances": len(records)}}


# --------------------------------------------------------------------------- MerLin
def run_merlin_crosscheck(cfg: dict, progress: Progress) -> dict:
    """Phase 04 adaptation: MerLin FeedForwardBlock vs the oracle and closed forms.

    For each instance pair (U, V) of the "last_outcome" family:

    - joint probabilities Pr_total[(p, s)] (Eq. 27) from MerLin ``probs()`` vs
      the oracle;
    - final probabilities Pr_final[s] (Eq. 28): MerLin marginal vs the closed
      form;
    - branch states |psi_p> (Eq. 33) from MerLin ``amplitudes()`` vs the oracle,
      element-wise, plus branch probabilities;
    - inner products <psi_p^U|psi_q^V> from MerLin vs Lemma 1, for all |p| = |q|;
    - kernel O (Eq. 39) from MerLin vs the oracle;
    - Algorithm 1 two-device success probability Pr_V[q] * O, computed from
      MerLin amplitudes, vs the Fock-space simulation of the second pass
      (``lib.estimators``), for outcome pairs with probability > 1e-12.
    """
    tolerance = float(cfg["merlin_crosscheck"]["tolerance"])
    if cfg["instances"]["family"] != "last_outcome":
        raise ValueError(
            "merlin_crosscheck needs instances.family = 'last_outcome' (MerLin bug 1)"
        )
    batches = list(build_dataloader(cfg, split="instances"))
    total = sum(len(pairs) for _, pairs in batches)
    records: list[dict] = []
    done = 0
    for _, pairs in batches:
        for pair in pairs:
            device_u, device_v = pair.device_u, pair.device_v
            m, n, k = pair.num_modes, pair.num_photons, pair.num_adaptive

            started = time.perf_counter()
            merlin_joint = adaptive_merlin.merlin_joint_probabilities(device_u)
            merlin_u = adaptive_merlin.merlin_branch_states(device_u)
            merlin_v = adaptive_merlin.merlin_branch_states(device_v)
            merlin_seconds = time.perf_counter() - started

            started = time.perf_counter()
            oracle_u = simulate_branches(device_u)
            oracle_v = simulate_branches(device_v)
            oracle_seconds = time.perf_counter() - started

            oracle_joint = {
                (*p, *s): abs(a) ** 2
                for p, state in oracle_u.items()
                for s, a in state.items()
            }
            joint_keys = set(merlin_joint) | set(oracle_joint)
            record: dict = {"m": m, "n": n, "k": k, "seed": pair.seed}
            record["joint_probability_max_abs_error"] = max(
                abs(merlin_joint.get(key, 0.0) - oracle_joint.get(key, 0.0))
                for key in joint_keys
            )
            record["merlin_probability_sum_error"] = abs(
                sum(merlin_joint.values()) - 1.0
            )

            eq28_error = 0.0
            for detected in range(n + 1):
                for s in fock_basis(m - k, n - detected):
                    merlin_final = sum(
                        merlin_joint.get((*p, *s), 0.0) for p in fock_basis(k, detected)
                    )
                    eq28_error = max(
                        eq28_error,
                        abs(merlin_final - final_probability(device_u, s)[0]),
                    )
            record["eq28_max_abs_error"] = eq28_error

            branch_error = state_error = 0.0
            for outcome in set(merlin_u) | set(oracle_u):
                merlin_state = merlin_u.get(outcome, {})
                oracle_state = oracle_u.get(outcome, {})
                branch_error = max(
                    branch_error,
                    abs(squared_norm(merlin_state) - squared_norm(oracle_state)),
                )
                for occupation in set(merlin_state) | set(oracle_state):
                    state_error = max(
                        state_error,
                        abs(
                            merlin_state.get(occupation, 0.0)
                            - oracle_state.get(occupation, 0.0)
                        ),
                    )
            record["branch_probability_max_abs_error"] = branch_error
            record["branch_state_max_abs_error"] = state_error

            lemma1_error = kernel_error = algorithm1_error = 0.0
            algorithm1_pairs = 0
            for p, q in adaptive_merlin.all_adaptive_outcome_pairs(n, k):
                merlin_inner = inner_product(merlin_u.get(p, {}), merlin_v.get(q, {}))
                lemma1_value, _ = inner_product_lemma1(device_u, device_v, p, q)
                lemma1_error = max(lemma1_error, abs(merlin_inner - lemma1_value))
                prob_p = squared_norm(merlin_u.get(p, {}))
                prob_q = squared_norm(merlin_v.get(q, {}))
                if prob_p <= 1e-12 or prob_q <= 1e-12:
                    continue
                merlin_kernel = normalised_overlap(merlin_inner, prob_p, prob_q)
                oracle_kernel = normalised_overlap(
                    inner_product(oracle_u[p], oracle_v[q]),
                    squared_norm(oracle_u[p]),
                    squared_norm(oracle_v[q]),
                )
                kernel_error = max(kernel_error, abs(merlin_kernel - oracle_kernel))
                exact = algorithm1_success_probabilities(device_u, device_v, p, q)
                algorithm1_error = max(
                    algorithm1_error,
                    abs(prob_q * merlin_kernel - exact["success_given_p"]),
                )
                algorithm1_pairs += 1
            record.update(
                lemma1_inner_product_max_abs_error=lemma1_error,
                kernel_eq39_max_abs_error=kernel_error,
                algorithm1_two_device_max_abs_error=algorithm1_error,
                algorithm1_pairs_checked=algorithm1_pairs,
            )

            error_keys = [key for key in record if key.endswith("_error")]
            for key in error_keys:
                record[key] = float(record[key])
            record["max_error"] = max(record[key] for key in error_keys)
            record["passed"] = record["max_error"] <= tolerance
            record["merlin_seconds"] = merlin_seconds
            record["oracle_seconds"] = oracle_seconds
            records.append(record)
            done += 1
            progress(done, total, record)

    error_keys = sorted(
        {
            key
            for record in records
            for key in record
            if key.endswith("_error") and key != "max_error"
        }
    )
    first_device = batches[0][1][0].device_u
    summary = {
        "tolerance": tolerance,
        "instances": len(records),
        "all_passed": all(record["passed"] for record in records),
        "max_error_by_check": {
            key: max(record[key] for record in records) for key in error_keys
        },
        "algorithm1_pairs_checked": sum(
            record["algorithm1_pairs_checked"] for record in records
        ),
        "hardware": adaptive_merlin.describe(first_device),
    }
    return {"records": records, "summary": summary}


EXPERIMENTS: dict[str, Callable[[dict, Progress], dict]] = {
    "identities": run_identities,
    "scaling_probability": run_scaling_probability,
    "scaling_overlap": run_scaling_overlap,
    "adaptive_outcomes": run_adaptive_outcomes,
    "algorithm1_shots": run_algorithm1_shots,
    "gurvits": run_gurvits,
    "merlin_crosscheck": run_merlin_crosscheck,
}

__all__ = ["EXPERIMENTS"]
