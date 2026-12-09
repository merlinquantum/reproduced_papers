"""Independent checks of lib/bayes.py (exact 1D Bayes error) and lib/count_bayes.py.

References: explicit enumeration of full shot records, adaptive quadrature
(scipy.integrate.quad) per class interval, and Monte Carlo sampling of the
generative model (latent phase drawn once per inference, S shots given it).

Run from papers/QCS_quantum_sensing:
    ../../.venv/bin/python review/check_bayes.py
"""

from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np
from scipy.integrate import quad

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from lib.bayes import bayes_error_binomial, ramsey_prob_one  # noqa: E402
from lib.count_bayes import (  # noqa: E402
    bayes_decisions,
    count_patterns,
    expected_error,
)
from lib.tasks import interval_task_1d  # noqa: E402


def interval_classes(num_regions, equal=False):
    task = interval_task_1d(num_regions, 10, equal_spacing=equal)
    return task.class_intervals


def reference_joint_by_record(prob_one, intervals, num_shots):
    """P(record r, class c) for every full binary record, by adaptive quadrature."""
    total_length = [sum(h - lo for lo, h in iv) for iv in intervals]
    records = list(itertools.product((0, 1), repeat=num_shots))
    joint = np.zeros((len(records), len(intervals)))
    for r, record in enumerate(records):
        ones = sum(record)
        for c, iv in enumerate(intervals):
            value = 0.0
            for lo, hi in iv:
                value += quad(
                    lambda t: (
                        prob_one(t) ** ones * (1 - prob_one(t)) ** (num_shots - ones)  # noqa: B023 (closure is called within the same iteration)
                    ),
                    lo,
                    hi,
                    epsabs=1e-13,
                    epsrel=1e-12,
                    limit=200,
                )[0]
            joint[r, c] = 0.5 * value / total_length[c]
    return records, joint


def reference_error_counts_quad(prob_one, intervals, num_shots):
    """Exact Bayes error with count statistics, each integral by quad."""
    from scipy.stats import binom

    total_length = [sum(h - lo for lo, h in iv) for iv in intervals]
    joint = np.zeros((num_shots + 1, len(intervals)))
    for k in range(num_shots + 1):
        for c, iv in enumerate(intervals):
            joint[k, c] = (
                0.5
                * sum(
                    quad(
                        lambda t: binom.pmf(k, num_shots, prob_one(t)),  # noqa: B023 (closure is called within the same iteration)
                        lo,
                        hi,
                        epsabs=1e-14,
                        epsrel=1e-12,
                        limit=400,
                    )[0]
                    for lo, hi in iv
                )
                / total_length[c]
            )
    return 1 - joint.max(axis=1).sum(), joint


def sample_class(intervals, n, rng):
    lengths = np.array([h - lo for lo, h in intervals])
    pick = rng.choice(len(intervals), size=n, p=lengths / lengths.sum())
    lows = np.array([lo for lo, _ in intervals])[pick]
    return lows + rng.random(n) * lengths[pick]


def main():
    rng = np.random.default_rng(7)

    print(
        "== 1. Tiny instance: full-record enumeration (S = 3, R = 2 unequal, nonmonotone p) =="
    )
    intervals = interval_classes(2)

    def p_one(t):
        return 0.5 + 0.45 * np.sin(9 * t + 0.4) * np.cos(3 * t)

    records, joint = reference_joint_by_record(p_one, intervals, 3)
    error_records = 1 - joint.max(axis=1).sum()
    grid = np.linspace(0, np.pi / 4, 4001)
    error_lib = bayes_error_binomial(p_one(grid), grid, intervals, 3)
    print(f"full-record enumeration + quad : {100 * error_records:.6f} %")
    print(f"lib bayes_error_binomial (4001): {100 * error_lib:.6f} %")
    print(
        f"difference                     : {100 * abs(error_records - error_lib):.2e} pp"
    )
    # sufficiency: records with the same count must have proportional class likelihoods
    by_count = {}
    for record, row in zip(records, joint):
        by_count.setdefault(sum(record), []).append(row / row.sum())
    spread = max(np.ptp(np.array(v), axis=0).max() for v in by_count.values())
    print(
        f"sufficiency of the count: max posterior spread within a count = {spread:.2e}"
    )

    print(
        "\n== 2. Monte Carlo of the generative model (latent fixed across the S shots) =="
    )
    num_shots = 3
    decisions = dict.fromkeys(range(num_shots + 1))
    for k in decisions:
        rows = [row for rec, row in zip(records, joint) if sum(rec) == k]
        decisions[k] = int(np.argmax(np.sum(rows, axis=0)))
    samples = 2_000_000
    labels = rng.integers(0, 2, samples)
    thetas = np.where(
        labels == 0,
        sample_class(intervals[0], samples, rng),
        sample_class(intervals[1], samples, rng),
    )
    counts = rng.binomial(num_shots, p_one(thetas))
    predicted = np.vectorize(decisions.get)(counts)
    mc = np.mean(predicted != labels)
    se = np.sqrt(mc * (1 - mc) / samples)
    print(
        f"MC error {100 * mc:.4f} % +- {100 * se:.4f} (1 s.e.) vs exact {100 * error_records:.4f} %"
    )
    wrong_order = []
    for k in range(num_shots + 1):
        # wrong model: latent redrawn for every shot -> Binomial(S, mean p over class)
        from scipy.stats import binom

        means = [
            sum(quad(p_one, lo, hi)[0] for lo, hi in iv) / sum(h - lo for lo, h in iv)
            for iv in intervals
        ]
        wrong_order.append([0.5 * binom.pmf(k, num_shots, m) for m in means])
    print(
        "wrong integration order (latent redrawn per shot) would give "
        f"{100 * (1 - np.max(wrong_order, axis=1).sum()):.4f} %"
    )

    print("\n== 3. Integration accuracy: Ramsey QS, R = 6 unequal, S = 64 ==")
    intervals6 = interval_classes(6)
    reference, _ = reference_error_counts_quad(ramsey_prob_one, intervals6, 64)
    print(f"quad reference: {100 * reference:.6f} %")
    for points in (1001, 2001, 4001, 16001, 64001):
        grid = np.linspace(0, np.pi / 4, points)
        value = bayes_error_binomial(ramsey_prob_one(grid), grid, intervals6, 64)
        print(
            f"grid {points:6d}: {100 * value:.6f} %  (error {100 * (value - reference):+.2e} pp)"
        )

    print("\n== 4. Null cases ==")
    same = [intervals6[0], intervals6[0]]
    grid = np.linspace(0, np.pi / 4, 4001)
    print(
        "identical class densities: "
        f"{100 * bayes_error_binomial(ramsey_prob_one(grid), grid, same, 64):.6f} % (must be 50)"
    )
    print(
        "outcome independent of theta: "
        f"{100 * bayes_error_binomial(np.full(grid.size, 0.3), grid, intervals6, 64):.6f} % (must be 50)"
    )
    indicator = np.array(
        [any(lo <= t <= hi for lo, hi in intervals6[1]) for t in grid], float
    )
    print(
        "noiseless sensor p = indicator(class 1), S = 1: "
        f"{100 * bayes_error_binomial(indicator, grid, intervals6, 1):.4f} % (must be ~0)"
    )

    print(
        "\n== 5. count_bayes: tiny K = 4, S = 2 instance vs full-record enumeration =="
    )
    num_train = 60
    train_probs = rng.dirichlet(np.ones(4), size=num_train)
    train_labels = rng.integers(0, 3, num_train)
    patterns = count_patterns(4, 2)
    lib_decisions = bayes_decisions(patterns, train_probs, train_labels, 3)
    # reference: sum over ordered 2-shot records mapped to their count vector
    ref_decisions = []
    for pattern in patterns:
        posterior = np.zeros(3)
        for record in itertools.product(range(4), repeat=2):
            if np.array_equal(np.bincount(record, minlength=4), pattern):
                for p, y in zip(train_probs, train_labels):
                    posterior[y] += p[record[0]] * p[record[1]]
        # mean over class members times class prior == sum over class members / N
        ref_decisions.append(int(np.argmax(posterior)))
    print(
        f"decision agreement: {np.mean(lib_decisions == np.array(ref_decisions)) * 100:.1f} %"
    )
    eval_probs = rng.dirichlet(np.ones(4), size=40)
    eval_labels = rng.integers(0, 3, 40)
    exact = expected_error(patterns, lib_decisions, eval_probs, eval_labels)
    draws = 400_000
    idx = rng.integers(0, 40, draws)
    shots = np.array([rng.multinomial(2, eval_probs[i]) for i in idx[:100_000]])
    lookup = {tuple(p): d for p, d in zip(patterns, lib_decisions)}
    mc = np.mean(
        [lookup[tuple(s)] != eval_labels[i] for s, i in zip(shots, idx[:100_000])]
    )
    print(
        f"expected_error exact {100 * exact:.3f} % vs MC {100 * mc:.3f} % +- {100 * np.sqrt(mc * (1 - mc) / 1e5):.3f}"
    )

    print("\n== 6. count_bayes null case: labels independent of the input ==")
    task = interval_task_1d(6, 2000)
    probs_train = np.stack(
        [1 - ramsey_prob_one(task.x_train[:, 0]), ramsey_prob_one(task.x_train[:, 0])],
        1,
    )
    probs_test = np.stack(
        [1 - ramsey_prob_one(task.x_test[:, 0]), ramsey_prob_one(task.x_test[:, 0])], 1
    )
    shuffled = rng.permutation(task.y_train)
    patterns2 = count_patterns(2, 64)
    null_dec = bayes_decisions(patterns2, probs_train, shuffled, 2)
    print(
        "held-out error with shuffled training labels: "
        f"{100 * expected_error(patterns2, null_dec, probs_test, rng.permutation(task.y_test)):.2f} % (expect ~50)"
    )

    print(
        "\n== 7. Plug-in count-Bayes vs exact Bayes (1 qubit, Ramsey, R = 6, S = 64) =="
    )
    task = interval_task_1d(6, 6000)
    p_train = ramsey_prob_one(task.x_train[:, 0])
    p_test = ramsey_prob_one(task.x_test[:, 0])
    dec = bayes_decisions(
        patterns2, np.stack([1 - p_train, p_train], 1), task.y_train, 2
    )
    plug = expected_error(
        patterns2, dec, np.stack([1 - p_test, p_test], 1), task.y_test
    )
    print(
        f"plug-in rule, test inputs: {100 * plug:.4f} %   exact population Bayes: {100 * reference:.4f} %"
    )


if __name__ == "__main__":
    main()
