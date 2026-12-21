"""Fig. 3b and Fig. S3: unitary learning, hardware re-analysis and simulated success rates.

Usage::

    python utils/plot_unitary_learning.py <recompute run dir> <E6 SPSA sweep dir> \
        <E6E7 Adam sweep dir>

Writes ``fig3b_unitary_hardware`` (raw hardware parameters re-analysed, both closeness
metrics) to the recompute run directory and ``fig3_unitary_success`` (success rate vs
L per photon number, SPSA and Adam, plus second-round full-unitary success) to the
Adam sweep directory; both also go to ``results/``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from plot_common import PHOTON_COLORS, load_json, plt, save_figure

HARDWARE_RUNS = (("L=2_n=2", 2), ("L=3_n=1", 1), ("L=4_n=1", 1))


def plot_hardware(recompute_dir: Path) -> None:
    curves = np.load(recompute_dir / "curves.npz")
    figure, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    styles = {"L=2_n=2": "-", "L=3_n=1": "--", "L=4_n=1": ":"}
    for run_name, n_photons in HARDWARE_RUNS:
        epoch = curves[f"unitary_{run_name}_epoch"]
        for axis, key in zip(axes, ("closeness_identity_permutation", "closeness_eq8")):
            axis.plot(
                epoch,
                curves[f"unitary_{run_name}_{key}"],
                styles[run_name],
                color=PHOTON_COLORS[n_photons],
                label=run_name.replace("_", ", "),
            )
    axes[0].set_title(
        "as plotted in Fig. 3b: 1 - |tr W| / m (identity permutation)", fontsize=9
    )
    axes[1].set_title("paper Eq. 8: min over permutations and phases", fontsize=9)
    for axis in axes:
        axis.set_yscale("log")
        axis.set_xlabel("epoch (hardware SPSA step)")
        axis.legend(fontsize=8)
    axes[0].set_ylabel("matrix closeness C_M")
    save_figure(
        figure,
        "fig3b_unitary_hardware",
        recompute_dir,
        "raw-data re-analysis (authors' hardware parameters)",
    )


def success_table(sweep_dir: Path) -> dict[tuple[int, int], dict]:
    summary = load_json(sweep_dir / "summary.json")
    table = {}
    for row in summary["candidates"]:
        key = (row["candidate"]["task.n_photons"], row["candidate"]["task.n_states"])
        table[key] = row["aggregate"]
    return table


def plot_success(spsa_dir: Path, adam_dir: Path) -> None:
    spsa, adam = success_table(spsa_dir), success_table(adam_dir)
    figure, axes = plt.subplots(1, 3, figsize=(13, 3.6), sharey=True)
    panels = (
        (axes[0], spsa, "success_rate_final", "SPSA, 1500 it (hardware protocol)"),
        (axes[1], adam, "success_rate_final", "Adam, 1000 it (simulation script)"),
        (axes[2], adam, "second_round", "Adam + second round: full unitary"),
    )
    for axis, table, key, title in panels:
        for n_photons in (1, 2, 3):
            data_sizes = sorted(L for n, L in table if n == n_photons)
            if key == "second_round":
                rates = [
                    table[(n_photons, L)]["second_round"]["success_rate_full"]
                    for L in data_sizes
                ]
                errors = None
            else:
                rates = [table[(n_photons, L)][key] for L in data_sizes]
                intervals = [
                    table[(n_photons, L)]["success_rate_final_wilson95"]
                    for L in data_sizes
                ]
                # Clip float round-off at p = 0 and p = 1.
                errors = np.clip(
                    np.array(
                        [
                            [r - lo for r, (lo, _) in zip(rates, intervals)],
                            [hi - r for r, (_, hi) in zip(rates, intervals)],
                        ]
                    ),
                    0.0,
                    None,
                )
            axis.errorbar(
                data_sizes,
                rates,
                yerr=errors,
                fmt="o-",
                capsize=3,
                color=PHOTON_COLORS[n_photons],
                label=f"n = {n_photons}",
            )
        axis.set_title(title, fontsize=9)
        axis.set_xlabel("number of training states L")
        axis.set_xticks(range(1, 6))
        axis.legend(fontsize=8)
    axes[0].set_ylabel("success rate (C_M Eq. 8 < 0.01)")
    figure.suptitle(
        "m = 5 Haar targets: 20 targets x 5 initializations per point, Wilson 95 % intervals",
        fontsize=9,
    )
    save_figure(
        figure,
        "fig3_unitary_success",
        adam_dir,
        "paper-accurate simulation (noiseless)",
    )


if __name__ == "__main__":
    plot_hardware(Path(sys.argv[1]).resolve())
    plot_success(Path(sys.argv[2]).resolve(), Path(sys.argv[3]).resolve())
