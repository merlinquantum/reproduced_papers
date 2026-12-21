"""Fig. 2c, Fig. S1 and Fig. 2d: DQFIM ranks against Eq. 6 and Eq. 7.

Usage::

    python utils/plot_capacity.py <rank_vs_params run dir> <rank_vs_data m=10 run dir>

Reads ``metrics.json`` of a ``capacity_original`` run (rank vs number of parameters,
m = 6) and a ``capacity_m10_original`` run (maximal rank vs L, m = 10) and writes
``fig2c_s1_capacity`` and ``fig2d_capacity_vs_data`` to each run directory and
``results/``.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
from plot_common import PHOTON_COLORS, load_json, plt, save_figure

SCOPE = "exact numerics (noiseless DQFIM ranks)"


def plot_rank_vs_params(run_dir: Path) -> None:
    rows = load_json(run_dir / "metrics.json")["rows"]
    figure, (left, right) = plt.subplots(1, 2, figsize=(10, 3.8))
    for axis, cases, title in (
        (left, [(n, 1) for n in range(1, 6)], "Fig. 2c: QFIM rank, m = 6, L = 1"),
        (right, [(2, L) for L in (1, 2, 3)], "Fig. S1: DQFIM rank, m = 6, n = 2"),
    ):
        for index, (n_photons, n_data) in enumerate(cases):
            selected = sorted(
                (
                    r
                    for r in rows
                    if r["n_photons"] == n_photons and r["n_data"] == n_data
                ),
                key=lambda r: r["n_params"],
            )
            if not selected:
                continue
            k = [r["n_params"] for r in selected]
            mean = [r["rank_mean"] for r in selected]
            spread = [(min(r["ranks"]), max(r["ranks"])) for r in selected]
            color = PHOTON_COLORS[n_photons] if axis is left else f"C{index}"
            label = f"n = {n_photons}" if axis is left else f"L = {n_data}"
            axis.plot(k, mean, "o-", ms=3, color=color, label=label)
            axis.fill_between(k, *zip(*spread), color=color, alpha=0.15, lw=0)
            axis.axhline(selected[0]["eq6"], ls="--", lw=1, color=color)
        axis.set_xlabel("number of parameters K")
        axis.set_ylabel("rank (eigenvalues > 1e-10)")
        axis.set_title(title, fontsize=10)
        axis.legend(fontsize=8)
    figure.suptitle(
        "Dashed: Eq. 6. Line: mean of 5 random circuits, band: min-max", fontsize=9
    )
    save_figure(figure, "fig2c_s1_capacity", run_dir, SCOPE)


def plot_rank_vs_data(run_dir: Path) -> None:
    metrics = load_json(run_dir / "metrics.json")
    rows = metrics["rows"]
    n_modes = rows[0]["n_modes"]
    figure, (left, right) = plt.subplots(1, 2, figsize=(10, 3.8))
    shown = (1, 2, 3, 9)
    for n_photons in shown:
        selected = sorted(
            (r for r in rows if r["n_photons"] == n_photons), key=lambda r: r["n_data"]
        )
        color = PHOTON_COLORS.get(n_photons, "C7")
        data_sizes = [0] + [r["n_data"] for r in selected]
        ranks = [0] + [
            min(r["maximal_ranks"]) for r in selected
        ]  # all Haar draws agree
        left.plot(data_sizes, ranks, "o-", ms=4, color=color, label=f"n = {n_photons}")
        left.plot(
            [r["n_data"] for r in selected],
            [r["eq6"] for r in selected],
            "x",
            color="k",
            ms=4,
        )
    left.axhline(n_modes**2 - 1, color="0.6", lw=0.8)
    left.set_xlabel("training-set size L")
    left.set_ylabel("maximal DQFIM rank R_L")
    left.set_title(f"Fig. 2d: m = {n_modes} (x: Eq. 6)", fontsize=10)
    left.legend(fontsize=8)

    critical = metrics["critical_data_size"]
    photons = [c["n_photons"] for c in critical]
    right.plot(
        photons,
        [c["observed"] for c in critical],
        "o-",
        label="observed (R_L = m^2 - 1)",
    )
    right.plot(
        photons, [c["eq7"] for c in critical], "s--", label="Eq. 7: ceil((m-1)/n) + 1"
    )
    right.plot(
        photons,
        [max(2, math.floor((n_modes - 1) / n) + 1) for n in photons],
        "x:",
        color="k",
        label="floor((m-1)/n) + 1",
    )
    right.set_xlabel("photon number n")
    right.set_ylabel("critical training-set size L_c")
    right.set_title(f"L_c, m = {n_modes}", fontsize=10)
    right.set_yticks(np.arange(1, n_modes + 1))
    right.legend(fontsize=8)
    save_figure(figure, "fig2d_capacity_vs_data", run_dir, SCOPE)


if __name__ == "__main__":
    plot_rank_vs_params(Path(sys.argv[1]).resolve())
    plot_rank_vs_data(Path(sys.argv[2]).resolve())
