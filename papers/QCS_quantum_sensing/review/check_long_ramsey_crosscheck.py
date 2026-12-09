"""Cross-check of stress_long_ramsey.json with lib.QSPSensor and Monte Carlo.

The long-interrogation Ramsey x(u) = cos^2(L u - phi) is loaded into the trainable
QSP sensor (theta_0 = pi/2, theta_L = -pi/2, other theta = 0, zeta_l = -phi/L), so
it is an explicit member of the QCS family. Its exact Bayes error (lib.bayes,
16 001-point grid) and a Monte Carlo estimate of the generative model are compared
with the scan value.
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from lib.bayes import bayes_error_binomial  # noqa: E402
from lib.qubit_sensors import QSPSensor  # noqa: E402
from lib.tasks import interval_task_1d  # noqa: E402

scan = json.loads(Path(__file__).with_name("stress_long_ramsey.json").read_text())
rng = np.random.default_rng(9)
for key, layers in (
    ("unequal_R6", 16),
    ("equal_R4", 16),
    ("equal_R2", 8),
    ("unequal_R6", 1),
):
    entry = scan[key][str(layers)]
    regions, equal = int(key[-1]), key.startswith("equal")
    iv = interval_task_1d(regions, 10, equal_spacing=equal).class_intervals
    shots = 64 // layers
    model = QSPSensor(1, layers, shots, 1, 2, generator=np.random.default_rng(0))
    with torch.no_grad():
        model.theta.zero_()
        model.theta[0] = np.pi / 2
        model.theta[-1] = -np.pi / 2
        model.zeta.fill_(-entry["phi"] / layers)
    grid = np.linspace(0, np.pi / 4, 16001)
    p1 = (
        model.qubit_probabilities(torch.tensor(grid[:, None]))[:, 0, 1].detach().numpy()
    )
    exact = 100 * bayes_error_binomial(p1, grid, iv, shots)
    # Monte Carlo: decision table from the exact class likelihoods, sampled data
    from scipy.stats import binom

    dens = [np.zeros_like(grid), np.zeros_like(grid)]
    for c in range(2):
        for lo, hi in iv[c]:
            dens[c] += (grid >= lo) & (grid <= hi)
    like = np.array(
        [
            [np.trapezoid(binom.pmf(k, shots, p1) * d, grid) for d in dens]
            for k in range(shots + 1)
        ]
    )
    decide = like.argmax(1)
    n = 400_000
    y = rng.integers(0, 2, n)
    lengths = [np.array([h - lo for lo, h in iv[c]]) for c in range(2)]
    u = np.empty(n)
    for c in range(2):
        m = y == c
        pick = rng.choice(len(iv[c]), size=m.sum(), p=lengths[c] / lengths[c].sum())
        u[m] = (
            np.array([lo for lo, _ in iv[c]])[pick]
            + rng.random(m.sum()) * lengths[c][pick]
        )
    p_u = model.qubit_probabilities(torch.tensor(u[:, None]))[:, 0, 1].detach().numpy()
    k = rng.binomial(shots, p_u)
    mc = 100 * np.mean(decide[k] != y)
    print(
        f"{key} L={layers} S={shots}: scan {entry['error_percent']:.2f} % | lib QSPSensor exact (16001) {exact:.2f} % | Monte Carlo {mc:.2f} +- {100 * np.sqrt(mc / 100 * (1 - mc / 100) / n):.2f} %"
    )
