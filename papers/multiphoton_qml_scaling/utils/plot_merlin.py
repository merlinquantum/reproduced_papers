"""Phase 04 figures: MerLin port check and photon-distinguishability study.

Usage::

    python utils/plot_merlin.py <P4_merlin_t09 sweep> <E8b sweep> \
        <P4_merlin_indistinguishability sweep> [<P4_merlin_distinguishable_control sweep>]

Writes ``merlin_port_fig4b`` (mean +- std test loss over 100 seeds, MerLin vs the
original simulator, same protocol) to the port sweep directory and
``merlin_distinguishability`` (test loss at the 300-epoch horizon vs photon
indistinguishability, n = 1, 2, 3, 20 seeds) to the noise sweep directory, and both to
``results/``.
"""

from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from plot_common import PHOTON_COLORS, padded, plt, save_figure, sweep_runs

HORIZON = 300


def curves_by(sweep_dir: Path, keys: tuple[str, ...]) -> dict[tuple, np.ndarray]:
    grouped = defaultdict(list)
    for run in sweep_runs(sweep_dir):
        group = tuple(run["candidate"][k] for k in keys)
        grouped[group].append(
            padded(np.load(run["path"] / "curves.npz")["test_loss"], HORIZON)
        )
    return {group: np.stack(curves) for group, curves in grouped.items()}


def plot_port(merlin_sweep: Path, original_sweep: Path) -> None:
    merlin = curves_by(merlin_sweep, ("model.n_photons",))
    original = curves_by(original_sweep, ("model.n_photons",))
    figure, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    epochs = np.arange(HORIZON)
    for axis, data, title in (
        (axes[0], original, "original simulator (Phase 03, E8b)"),
        (axes[1], merlin, "MerLin QuantumLayer, UNBUNCHED (Phase 04)"),
    ):
        for (n_photons,), curves in sorted(data.items()):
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
    figure.suptitle(
        "Fig. 4b protocol, mean +- std over 100 seeds (same seeds and initializations)",
        fontsize=9,
    )
    save_figure(
        figure,
        "merlin_port_fig4b",
        merlin_sweep,
        "MerLin adaptation, paper-accurate simulation, 100 seeds",
    )


def plot_distinguishability(noise_sweeps: list[Path]) -> None:
    data: dict[tuple, np.ndarray] = {}
    for sweep in noise_sweeps:
        data.update(curves_by(sweep, ("model.indistinguishability", "model.n_photons")))
    levels = sorted({level for level, _ in data})
    figure, axis = plt.subplots(figsize=(5.6, 3.8))
    for n_photons in sorted({n for _, n in data}):
        finals = [data[(level, n_photons)][:, -1] for level in levels]
        axis.errorbar(
            np.asarray(levels) + 0.006 * (n_photons - 2),
            [f.mean() for f in finals],
            yerr=[f.std(ddof=1) for f in finals],
            fmt="o-",
            capsize=3,
            color=PHOTON_COLORS[n_photons],
            label=f"n = {n_photons}",
        )
    axis.set_xlabel("photon indistinguishability (Perceval NoiseModel)")
    axis.set_ylabel("test loss at epoch 300 (mean +- std)")
    axis.set_title(
        "Vowel metric learning under partial distinguishability\n"
        "(FOCK space, n-photon collision-free post-selection, 20 seeds)",
        fontsize=9,
    )
    axis.legend(fontsize=8)
    save_figure(
        figure,
        "merlin_distinguishability",
        noise_sweeps[0],
        "MerLin adaptation, noisy simulation, 20 seeds",
    )


if __name__ == "__main__":
    paths = [Path(p).resolve() for p in sys.argv[1:]]
    plot_port(paths[0], paths[1])
    plot_distinguishability(paths[2:])
