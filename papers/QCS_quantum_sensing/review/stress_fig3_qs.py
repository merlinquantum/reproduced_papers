"""Stress test of the Fig. 3 QS baseline under a Bayes-optimal read-out.

Family: two uncoupled Ramsey qubits, qubit q senses u_q, full-contrast fringe
x_q(u) = cos^2(L u_q - phi_q), S = N / L shots, joint 4-outcome counts read out by
the plug-in Bayes rule of lib.count_bayes (validated in check_bayes.py). L = 1 is
the paper's conventional QS with an optimized bias point; L > 1 is a Ramsey
interferometer with a longer interrogation time and no intermediate control
(same budget N = L * S, same coherence time per shot as the QCS).

Protocol (no test leakage): the decision rule uses training inputs, configurations
are ranked on the validation split, and only the selected configuration is scored
on the test split. The scan uses 2 000 training and 2 000 validation inputs; the
selected configuration is re-fitted on all training inputs.

Also re-checks the stored 32.73 % (binary, paper bias zeta = 3 pi / 4, i.e. phi =
pi / 4) by Monte Carlo with an independent numpy decision rule.

Run from papers/QCS_quantum_sensing:
    ../../.venv/bin/python review/stress_fig3_qs.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.special import logsumexp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from lib.count_bayes import bayes_decisions, count_patterns, expected_error  # noqa: E402
from lib.tasks import logspirals_task  # noqa: E402


def joint_probs(x, layers, phis):
    p0 = np.cos(layers * x - np.asarray(phis)[None, :]) ** 2  # (n, 2)
    a, b = p0[:, 0], p0[:, 1]
    return np.stack([a * b, a * (1 - b), (1 - a) * b, (1 - a) * (1 - b)], axis=1)


def score(task, layers, shots, phis, train_idx, eval_x, eval_y, patterns):
    dec = bayes_decisions(
        patterns,
        joint_probs(task.x_train[train_idx], layers, phis),
        task.y_train[train_idx],
        task.num_classes,
    )
    return 100 * expected_error(
        patterns, dec, joint_probs(eval_x, layers, phis), eval_y
    ), dec


def monte_carlo_check(task, layers, shots, phis, samples, rng):
    """Independent numpy plug-in rule evaluated on sampled (u, counts) test draws."""
    train_p = joint_probs(task.x_train, layers, phis)
    log_train = np.log(np.clip(train_p, 1e-300, None))
    idx = rng.integers(0, task.y_test.size, samples)
    counts = np.array(
        [rng.multinomial(shots, p) for p in joint_probs(task.x_test[idx], layers, phis)]
    )
    wrong = 0
    for start in range(0, samples, 500):
        block = counts[start : start + 500]
        # multinomial coefficient is class independent: drop it
        loglik = block @ log_train.T  # (b, n_train)
        post = np.stack(
            [
                logsumexp(loglik[:, task.y_train == c], axis=1)
                for c in range(task.num_classes)
            ],
            axis=1,
        )  # equal class sizes, so class means and sums rank the same
        wrong += np.sum(post.argmax(1) != task.y_test[idx[start : start + 500]])
    err = wrong / samples
    return 100 * err, 100 * np.sqrt(err * (1 - err) / samples)


def main():
    rng = np.random.default_rng(11)
    out = {}
    for name, classes, n_total in (("binary", 2, 32), ("4class", 4, 64)):
        task = logspirals_task(6000 if classes == 2 else 3000, num_classes=classes)
        train_sub = rng.choice(task.y_train.size, 2000, replace=False)
        val_sub = rng.choice(task.y_val.size, 2000, replace=False)
        all_train = np.arange(task.y_train.size)
        print(
            f"== {name}: N = {n_total}; |u| max {np.abs(task.x_train).max():.3f} rad ==",
            flush=True,
        )

        # paper's fixed-bias Ramsey QS (phi = pi/4 on both qubits), full splits
        patterns = count_patterns(4, n_total)
        baseline, _ = score(
            task,
            1,
            n_total,
            [np.pi / 4] * 2,
            all_train,
            task.x_test,
            task.y_test,
            patterns,
        )
        out[f"{name}_paper_bias_L1"] = baseline
        print(f"paper bias (zeta = 3pi/4), L = 1: test {baseline:.2f} %", flush=True)
        if name == "binary":
            mc, se = monte_carlo_check(task, 1, n_total, [np.pi / 4] * 2, 20000, rng)
            out["binary_paper_bias_L1_montecarlo"] = [mc, se]
            print(
                f"  Monte Carlo, independent rule: {mc:.2f} +- {se:.2f} %", flush=True
            )

        phis = np.linspace(0, np.pi, 12, endpoint=False)
        for layers in [1, 2, 4, 8, 16, 32] + ([64] if n_total == 64 else []):
            shots = n_total // layers
            patterns = count_patterns(4, shots)
            start = time.time()
            coarse = {}
            for p1 in phis:
                for p2 in phis:
                    coarse[(p1, p2)] = score(
                        task,
                        layers,
                        shots,
                        [p1, p2],
                        train_sub,
                        task.x_val[val_sub],
                        task.y_val[val_sub],
                        patterns,
                    )[0]
            best = min(coarse, key=coarse.get)
            fine = {}
            step = np.pi / 48
            for d1 in range(-3, 4):
                for d2 in range(-3, 4):
                    cand = (best[0] + d1 * step, best[1] + d2 * step)
                    fine[cand] = score(
                        task,
                        layers,
                        shots,
                        list(cand),
                        train_sub,
                        task.x_val[val_sub],
                        task.y_val[val_sub],
                        patterns,
                    )[0]
            chosen = min(fine, key=fine.get)
            val_full, _ = score(
                task,
                layers,
                shots,
                list(chosen),
                all_train,
                task.x_val,
                task.y_val,
                patterns,
            )
            test_full, _ = score(
                task,
                layers,
                shots,
                list(chosen),
                all_train,
                task.x_test,
                task.y_test,
                patterns,
            )
            out[f"{name}_L{layers}_S{shots}"] = {
                "phis": [float(c) for c in chosen],
                "validation_error": val_full,
                "test_error": test_full,
                "scan_configs": len(coarse) + len(fine),
            }
            print(
                f"L={layers:2d} S={shots:2d} | phis=({chosen[0]:.3f}, {chosen[1]:.3f}) | "
                f"val {val_full:.2f} % | test {test_full:.2f} % | {time.time() - start:.0f}s",
                flush=True,
            )
    Path(__file__).with_name("stress_fig3_qs.json").write_text(
        json.dumps(out, indent=1)
    )


if __name__ == "__main__":
    main()
