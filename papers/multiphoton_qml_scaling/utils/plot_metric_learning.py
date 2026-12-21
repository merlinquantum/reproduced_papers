"""Fig. 4b, 4c/4d and S7: metric learning on vowels, simulation vs stored logs and hardware.

Usage::

    python utils/plot_metric_learning.py fig4b <recompute run> <E8b sweep> <E8 sweep>
    python utils/plot_metric_learning.py fig4cd <recompute run> <E11 sweep>
    python utils/plot_metric_learning.py figS7 <recompute run> <E9 sweep> <E8b sweep>

``fig4b``: mean +- std test loss over 100 seeds, epochs 0..299 (authors' padding),
ours (stored-log settings E8b, and released-code settings E8) against the authors'
stored logs. ``fig4cd``: hardware test pairwise accuracy and loss (raw data re-analysed)
against the distribution of simulated SPSA runs of the same protocol. ``figS7``: test
loss at the 300-epoch horizon vs n for every threshold, ours against stored.
"""

from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from plot_common import PHOTON_COLORS, padded, plt, save_figure, sweep_runs

HORIZON = 300


def sweep_curves(sweep_dir: Path, key: str = "test_loss") -> dict[tuple, np.ndarray]:
    """Padded per-seed curves grouped by (threshold or None, n_photons)."""
    grouped = defaultdict(list)
    for run in sweep_runs(sweep_dir):
        candidate = run["candidate"]
        group = (candidate.get("training.threshold", 0.9), candidate["model.n_photons"])
        grouped[group].append(padded(np.load(run["path"] / "curves.npz")[key], HORIZON))
    return {group: np.stack(curves) for group, curves in grouped.items()}


def plot_fig4b(
    recompute_dir: Path, fig4_logs_sweep: Path, released_sweep: Path
) -> None:
    stored = np.load(recompute_dir / "curves.npz")
    ours = sweep_curves(fig4_logs_sweep)
    released = sweep_curves(released_sweep)
    figure, axes = plt.subplots(1, 3, figsize=(14, 3.8), sharey=True)
    epochs = np.arange(HORIZON)
    sources = (
        (axes[0], None, "authors' stored logs (fig4/sim_all_logs.npy)"),
        (axes[1], ours, "ours: stored-log settings (patience 30)"),
        (axes[2], released, "ours: released code (patience 20, 300 epochs)"),
    )
    for axis, data, title in sources:
        for n_photons in range(1, 6):
            if data is None:
                mean = stored[f"simlog_0.90_photon_{n_photons}_test_loss_mean"]
                std = stored[f"simlog_0.90_photon_{n_photons}_test_loss_std"]
            else:
                curves = data[(0.9, n_photons)]
                mean, std = curves.mean(axis=0), curves.std(axis=0)
            color = PHOTON_COLORS[n_photons]
            axis.plot(epochs, mean, color=color, label=f"n = {n_photons}")
            axis.fill_between(
                epochs, mean - std, mean + std, color=color, alpha=0.12, lw=0
            )
        axis.set_yscale("log")
        axis.set_xlabel("epoch")
        axis.set_title(title, fontsize=9)
        axis.legend(fontsize=8)
    axes[0].set_ylabel("simulated test loss (t = 0.9)")
    figure.suptitle("Fig. 4b: mean +- std over 100 seeds", fontsize=9)
    save_figure(
        figure,
        "fig4b_metric_simulation",
        fig4_logs_sweep,
        "paper-accurate simulation, 100 seeds",
    )


def plot_fig4cd(recompute_dir: Path, spsa_sweep: Path) -> None:
    stored = np.load(recompute_dir / "curves.npz")
    groups = defaultdict(list)
    for run in sweep_runs(spsa_sweep):
        groups[run["candidate"]["model.input_state"]].append(
            np.load(run["path"] / "curves.npz")
        )
    labels = {
        "hardware_n2": ("n = 2 |100001>", 2),
        "hardware_n1": ("n = 1 superposition", 1),
        "leading_ones": ("n = 1 Fock |100000>", 3),
    }
    figure, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for state, (label, color_key) in labels.items():
        color = PHOTON_COLORS[color_key]
        for axis, key in zip(axes, ("test_pair_accuracy", "test_loss")):
            curves = np.stack([c[key] for c in groups[state]])
            steps = groups[state][0]["epoch"]
            # Percentile band: a +-std band crosses zero on the log-scale loss axis.
            low, median, high = np.percentile(curves, [16, 50, 84], axis=0)
            axis.plot(
                steps, median, color=color, label=f"sim {label} (20 seeds, median)"
            )
            axis.fill_between(steps, low, high, color=color, alpha=0.12, lw=0)
    for run_name, n_photons in (("n=1_0.9", 1), ("n=2_0.9", 2)):
        prefix = f"metric_{run_name}"
        for axis, key in zip(axes, ("test_pair_accuracy", "test_loss")):
            axis.plot(
                stored[f"{prefix}_test_step"],
                stored[f"{prefix}_{key}"],
                "o",
                ms=3,
                color=PHOTON_COLORS[n_photons],
                mec="k",
                mew=0.4,
                label=f"hardware n = {n_photons} (1 run)",
            )
    axes[0].set_ylabel("test pairwise accuracy (t = 0.9)")
    axes[1].set_ylabel("test loss")
    axes[1].set_yscale("log")
    for axis in axes:
        axis.set_xlabel("SPSA step")
        axis.legend(fontsize=7)
    figure.suptitle(
        "Fig. 4c/4d: hardware ansatz, SPSA a = 150. Markers: authors' hardware data re-analysed;"
        " lines: noiseless simulation median, band 16-84 %",
        fontsize=9,
    )
    save_figure(
        figure,
        "fig4cd_metric_hardware",
        spsa_sweep,
        "raw-data re-analysis + noiseless simulation, 20 seeds",
    )


def plot_figS7(
    recompute_dir: Path, thresholds_sweep: Path, fig4_logs_sweep: Path
) -> None:
    stored = np.load(recompute_dir / "curves.npz")
    ours = {**sweep_curves(thresholds_sweep), **sweep_curves(fig4_logs_sweep)}
    thresholds = sorted({t for t, _ in ours})
    figure, axes = plt.subplots(
        1, len(thresholds), figsize=(3.1 * len(thresholds), 3.4)
    )
    photons = np.arange(1, 6)
    for axis, threshold in zip(axes, thresholds):
        ours_final = [ours[(threshold, n)][:, -1] for n in photons]
        stored_final = [
            stored[f"simlog_{threshold:.2f}_photon_{n}_final_test_loss"]
            for n in photons
        ]
        for values, offset, color, label in (
            (stored_final, -0.12, "0.5", "stored logs"),
            (ours_final, 0.12, "C3", "ours"),
        ):
            means = [v.mean() for v in values]
            stds = [v.std(ddof=1) for v in values]
            axis.errorbar(
                photons + offset,
                means,
                yerr=stds,
                fmt="o",
                capsize=3,
                color=color,
                label=label,
            )
        axis.set_title(f"t = {threshold}", fontsize=9)
        axis.set_xlabel("photon number n")
        axis.set_xticks(photons)
        axis.set_yscale("log")
    axes[0].set_ylabel("test loss at epoch 300 (mean +- std)")
    axes[0].legend(fontsize=8)
    figure.suptitle("Fig. S7: 100 seeds per point, stored-log settings", fontsize=9)
    save_figure(
        figure,
        "figS7_metric_thresholds",
        thresholds_sweep,
        "paper-accurate simulation, 100 seeds",
    )


if __name__ == "__main__":
    command, *paths = sys.argv[1:]
    resolved = [Path(p).resolve() for p in paths]
    {"fig4b": plot_fig4b, "fig4cd": plot_fig4cd, "figS7": plot_figS7}[command](
        *resolved
    )
