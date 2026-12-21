"""Reconcile "long Ramsey is contained in the QCS family" with "Ramsey 12.92 % vs QCS 15.69 %".

Task: equal-region interval task, R = 4, theta ~ U(class intervals), priors 1/2,
N = L * S = 64. Read-out: exact Bayes rule on the count k ~ Binomial(S, x(u))
(lib.bayes). Every number below is produced by the same evaluator:
lib.qubit_sensors.QSPSensor -> lib.bayes.bayes_error_binomial on 4 001- and
16 001-point grids.

Configurations:
  R16x4  long Ramsey, 16 coherent periods per shot, S = 4 shots   (the 12.92 % comparator)
  Q16x4  QCS with L = 16, S = 4 (same (L, S) as R16x4: containment holds here)
  R16x1  long Ramsey, 16 periods, S = 1, embedded in a QCS with L = 64 via echo
         cancellation of the other 48 sensing periods
  Q64x1  QCS with L = 64, S = 1 (the 15.69 % "oracle" configuration)

Optimizer: Adam on the exact Bayes error (subgradient of min), lr 0.01 with
cosine decay, best incumbent (lowest objective seen) retained and re-scored by lib.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from lib.bayes import bayes_error_binomial, class_densities_on_grid  # noqa: E402
from lib.qubit_sensors import QSPSensor  # noqa: E402
from lib.tasks import interval_task_1d  # noqa: E402
from stress_qcs_oracle import bayes_error_torch, prob_one  # noqa: E402

torch.set_default_dtype(torch.float64)
INTERVALS = interval_task_1d(4, 10, equal_spacing=True).class_intervals


def lib_score(theta, zeta, shots):
    layers = len(zeta)
    model = QSPSensor(1, layers, shots, 1, 2, generator=np.random.default_rng(0))
    with torch.no_grad():
        model.theta.copy_(torch.as_tensor(theta)[:, None])
        model.zeta.copy_(torch.as_tensor(zeta)[:, None])
    out = {}
    for points in (4001, 16001):
        grid = np.linspace(0, np.pi / 4, points)
        p1 = (
            model.qubit_probabilities(torch.tensor(grid[:, None]))[:, 0, 1]
            .detach()
            .numpy()
        )
        out[points] = 100 * bayes_error_binomial(p1, grid, INTERVALS, shots)
    return out, model


def ramsey_params(layers_total, coherent, phi):
    """QCS angles that implement cos^2(coherent * u - phi) with `coherent` periods.

    The first `coherent` layers accumulate phase (theta_0 = pi/2, then 0). The
    remaining layers use theta = pi: [S(u) Rz(pi)]^2 = -S(u) S(-u) = -I, so every
    pair of extra sensing periods cancels (spin echo). The final rotation is -pi/2.
    """
    theta = np.zeros(layers_total + 1)
    zeta = np.zeros(layers_total)
    theta[0] = np.pi / 2
    zeta[:coherent] = -phi / coherent
    theta[coherent:layers_total] = np.pi
    theta[-1] = -np.pi / 2
    return theta, zeta


def optimize_from(theta0, zeta0, shots, steps, grid_points, lr=0.01):
    grid_np = np.linspace(0, np.pi / 4, grid_points)
    grid = torch.tensor(grid_np)
    dens = torch.tensor(class_densities_on_grid(INTERVALS, grid_np))
    theta = torch.tensor(np.atleast_2d(theta0)).clone().requires_grad_()
    zeta = torch.tensor(np.atleast_2d(zeta0)).clone().requires_grad_()
    opt = torch.optim.Adam([theta, zeta], lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    best = (math.inf, None, None)
    for _ in range(steps + 1):
        err = bayes_error_torch(prob_one(theta, zeta, grid), dens, grid, shots)
        for b in range(err.shape[0]):
            if err[b].item() < best[0]:
                best = (
                    err[b].item(),
                    theta[b].detach().clone(),
                    zeta[b].detach().clone(),
                )
        opt.zero_grad()
        err.sum().backward()
        opt.step()
        sched.step()
    return best


def main():
    scan = json.loads(Path(__file__).with_name("stress_long_ramsey.json").read_text())
    phi16 = scan["equal_R4"]["16"]["phi"]
    out = {"task": "equal R=4, priors 1/2, N=64, Bayes on counts", "phi_R16x4": phi16}

    # R16x4 as explicit QCS parameters (L = 16, S = 4)
    theta, zeta = ramsey_params(16, 16, phi16)
    out["R16x4_as_QCS_L16_S4"], _ = lib_score(theta, zeta, 4)
    grid = np.linspace(0, np.pi / 4, 4001)
    out["R16x4_formula"] = 100 * bayes_error_binomial(
        np.cos(16 * grid - phi16) ** 2, grid, INTERVALS, 4
    )

    # Q16x4 initialized at the Ramsey point, incumbent retained
    best = optimize_from(theta, zeta, 4, 1500, 4001)
    out["Q16x4_from_Ramsey_init"], _ = lib_score(best[1].numpy(), best[2].numpy(), 4)
    # Q16x4 from 16 random starts
    gen = np.random.default_rng(1)
    best_r = optimize_from(
        2 * np.pi * gen.random((16, 17)),
        2 * np.pi * gen.random((16, 16)),
        4,
        1500,
        4001,
    )
    out["Q16x4_random16"], _ = lib_score(best_r[1].numpy(), best_r[2].numpy(), 4)

    # R16x1 embedded in L = 64 by echo cancellation; check the embedding is exact
    phis = np.linspace(0, np.pi, 721, endpoint=False)
    r16x1 = [
        bayes_error_binomial(np.cos(16 * grid - p) ** 2, grid, INTERVALS, 1)
        for p in phis
    ]
    phi_s1 = float(phis[int(np.argmin(r16x1))])
    out["R16x1_formula_best_phi"] = 100 * min(r16x1)
    theta64, zeta64 = ramsey_params(64, 16, phi_s1)
    out["R16x1_as_QCS_L64_S1"], model = lib_score(theta64, zeta64, 1)
    p0 = (
        model.qubit_probabilities(torch.tensor(grid[:, None]))[:, 0, 0].detach().numpy()
    )
    out["echo_embedding_max_dev_from_cos2"] = float(
        np.abs(p0 - np.cos(16 * grid - phi_s1) ** 2).max()
    )
    out["R64x1_formula_best_phi"] = 100 * scan["equal_R4"]["64"]["error_percent"] / 100

    # Q64x1 from the embedded Ramsey point and from 16 random starts (incumbents retained)
    best64 = optimize_from(theta64, zeta64, 1, 1500, 4001)
    out["Q64x1_from_R16x1_init"], _ = lib_score(best64[1].numpy(), best64[2].numpy(), 1)
    best64r = optimize_from(
        2 * np.pi * gen.random((16, 65)),
        2 * np.pi * gen.random((16, 64)),
        1,
        800,
        1001,
        lr=0.03,
    )
    out["Q64x1_random16_grid1001"], _ = lib_score(
        best64r[1].numpy(), best64r[2].numpy(), 1
    )
    for k, v in out.items():
        print(k, ":", v, flush=True)
    Path(__file__).with_name("reconcile_containment.json").write_text(
        json.dumps(out, indent=1, default=str)
    )


if __name__ == "__main__":
    main()
