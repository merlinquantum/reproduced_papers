"""Stress test: how low can the single-qubit QSP sensor go on the Fig. 2 task?

Optimizes the QSP angles directly on the exact population Bayes error (class
densities known, no shot sampling, no MLP), with many random restarts. This is an
oracle bound on what the architecture can reach. It is NOT the paper's training
procedure (finite-shot cross-entropy on a 12 000-sample training set).

The circuit is the code-frame QSP of lib/qubit_sensors.py, re-implemented here
with closed-form gates; the best solution is re-scored with lib.QSPSensor and
lib.bayes for cross-validation.

Run from papers/QCS_quantum_sensing:
    ../../.venv/bin/python review/stress_qcs_oracle.py [restarts] [steps]
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from lib.bayes import bayes_error_binomial, class_densities_on_grid  # noqa: E402
from lib.qubit_sensors import QSPSensor  # noqa: E402
from lib.tasks import interval_task_1d  # noqa: E402

torch.set_default_dtype(torch.float64)
GRID_POINTS = 1001  # optimization grid; final scores are recomputed by lib on 4001 and 16001 points


def prob_one(theta, zeta, grid):
    """P(outcome 1 | u) for a batch of circuits; theta (B, L+1), zeta (B, L)."""
    batch = theta.shape[0]
    s = 1 / math.sqrt(2)
    # H|0> = -i (|0> + |1>)/sqrt(2); global phases are irrelevant
    a = torch.full((batch, grid.numel()), s, dtype=torch.complex128)
    b = torch.full((batch, grid.numel()), s, dtype=torch.complex128)
    for layer in range(zeta.shape[1]):
        ph = torch.exp(-0.5j * theta[:, layer : layer + 1])
        a, b = a * ph, b * ph.conj()
        ang = grid[None, :] + zeta[:, layer : layer + 1]
        c, sn = torch.cos(ang), torch.sin(ang)
        a, b = c * a + 1j * sn * b, 1j * sn * a + c * b
    ph = torch.exp(-0.5j * theta[:, -1:])
    a, b = a * ph, b * ph.conj()
    # final Hadamard: amplitude of |1> is (a - b)/sqrt(2) up to phase
    return ((a - b).abs() ** 2) / 2


def bayes_error_torch(p1, densities, grid, num_shots):
    """Exact Bayes error for equal priors, differentiable (subgradient of min)."""
    weights = torch.tensor(np.gradient(grid.numpy()))  # trapezoid-like weights
    weights[0] /= 2
    weights[-1] /= 2
    counts = torch.arange(num_shots + 1, dtype=torch.float64)
    log_coef = (
        torch.lgamma(torch.tensor(num_shots + 1.0))
        - torch.lgamma(counts + 1)
        - torch.lgamma(num_shots - counts + 1)
    )
    p = p1.clamp(1e-15, 1 - 1e-15)
    # likelihood (B, k, grid)
    like = torch.exp(
        log_coef[None, :, None]
        + counts[None, :, None] * torch.log(p)[:, None, :]
        + (num_shots - counts)[None, :, None] * torch.log1p(-p)[:, None, :]
    )
    joint = 0.5 * torch.einsum("bkg,cg,g->bkc", like, densities, weights)
    return joint.min(dim=2).values.sum(dim=1)


def optimize(intervals, num_layers, num_shots, restarts, steps, seed):
    grid_np = np.linspace(0, np.pi / 4, GRID_POINTS)
    grid = torch.tensor(grid_np)
    densities = torch.tensor(class_densities_on_grid(intervals, grid_np))
    gen = torch.Generator().manual_seed(seed)
    theta = (
        2 * math.pi * torch.rand(restarts, num_layers + 1, generator=gen)
    ).requires_grad_()
    zeta = (
        2 * math.pi * torch.rand(restarts, num_layers, generator=gen)
    ).requires_grad_()
    opt = torch.optim.Adam([theta, zeta], lr=0.03)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for _ in range(steps):
        opt.zero_grad()
        err = bayes_error_torch(prob_one(theta, zeta, grid), densities, grid, num_shots)
        err.sum().backward()
        opt.step()
        sched.step()
    with torch.no_grad():
        err = bayes_error_torch(prob_one(theta, zeta, grid), densities, grid, num_shots)
    order = torch.argsort(err)
    return err.numpy(), theta.detach()[order[0]], zeta.detach()[order[0]]


def rescore_with_lib(intervals, theta, zeta, num_shots):
    """Load the best angles into lib.QSPSensor and score with lib.bayes."""
    num_layers = zeta.numel()
    model = QSPSensor(
        1, num_layers, num_shots, 1, 2, generator=np.random.default_rng(0)
    )
    with torch.no_grad():
        model.theta.copy_(theta[:, None])
        model.zeta.copy_(zeta[:, None])
    out = {}
    for points in (4001, 16001):
        grid = np.linspace(0, np.pi / 4, points)
        p1 = (
            model.qubit_probabilities(torch.tensor(grid[:, None]))[:, 0, 1]
            .detach()
            .numpy()
        )
        out[points] = 100 * bayes_error_binomial(p1, grid, intervals, num_shots)
    return out


def main():
    restarts = int(sys.argv[1]) if len(sys.argv) > 1 else 64
    steps = int(sys.argv[2]) if len(sys.argv) > 2 else 1500
    intervals = interval_task_1d(6, 10).class_intervals
    results = {}
    for num_layers in (64, 32, 16, 8):
        num_shots = 64 // num_layers
        start = time.time()
        errors, theta, zeta = optimize(
            intervals, num_layers, num_shots, restarts, steps, seed=num_layers
        )
        lib_scores = rescore_with_lib(intervals, theta, zeta, num_shots)
        errors_pct = np.sort(100 * errors)
        results[f"L{num_layers}_S{num_shots}"] = {
            "restarts": restarts,
            "steps": steps,
            "best": float(errors_pct[0]),
            "median": float(np.median(errors_pct)),
            "best_of_6_median_estimate": float(
                np.median(
                    [
                        np.random.default_rng(k)
                        .choice(errors_pct, 6, replace=False)
                        .min()
                        for k in range(2000)
                    ]
                )
            ),
            "lib_rescore_best": lib_scores,
            "seconds": time.time() - start,
        }
        r = results[f"L{num_layers}_S{num_shots}"]
        print(
            f"L={num_layers:2d} S={num_shots:2d} | best {r['best']:.2f} % | median {r['median']:.2f} % | "
            f"typical best-of-6 {r['best_of_6_median_estimate']:.2f} % | lib rescore "
            f"{lib_scores[4001]:.3f} (4001) {lib_scores[16001]:.3f} (16001) | {r['seconds']:.0f}s",
            flush=True,
        )
    Path(__file__).with_name("stress_qcs_oracle.json").write_text(
        json.dumps(results, indent=1)
    )


if __name__ == "__main__":
    main()
