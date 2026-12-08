"""Phase 05 figure: photonic model vs matched classical learner and controls.

Usage::

    python utils/plot_comparison.py [results/comparison.json] [--sweep-dir <dir>]

Reads the structured comparison written by ``utils/report_comparison.py`` and writes
``p5_fair_comparison.{png,pdf}`` to ``results/`` and to ``--sweep-dir`` (default: the
photonic final sweep recorded in the comparison inputs).

Panel (a): final test loss (linear axis), mean +- std over 100 seeds, against photon number n; each
classical learner is drawn at the n whose embedding dimension C(6, n) it matches.
Panel (b): final test pair accuracy at t = 0.9. Hollow markers: the paper's stored
Fig. 4b logs (untuned lr 0.1, different schedule; partially commensurable). Dashed
line (panel b) and note (panel a): the untrained raw-feature floor.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
from plot_common import RESULTS_DIR, load_json, plt, save_figure

FAMILIES = {
    "photonic": ("photonic n = ", "#00A087", "o", "photonic (reproduced, tuned lr)"),
    "merlin": ("MerLin n = ", "#4DBBD5", "x", "MerLin adaptation"),
    "frozen": ("frozen circuit n = ", "#8491B4", "s", "frozen circuit (24 params)"),
    "paper": (
        "paper stored logs n = ",
        "#3C5488",
        "o",
        "paper stored logs (lr 0.1, untuned)",
    ),
}
CLASSICAL_COLORS = {1: "#E64B35", 2: "#F39B7F"}


def by_name(report: dict) -> dict[str, dict]:
    return {row["system"]: row for row in report["systems"]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "comparison", nargs="?", default=str(RESULTS_DIR / "comparison.json")
    )
    parser.add_argument("--sweep-dir", default=None)
    args = parser.parse_args()
    report = load_json(Path(args.comparison))
    systems = by_name(report)
    sweep_dir = Path(args.sweep_dir or report["inputs"]["photonic"])

    figure, axes = plt.subplots(1, 2, figsize=(11, 4.0))
    photons = np.arange(1, 6)
    offsets = {"photonic": -0.15, "merlin": -0.05, "frozen": 0.05, "paper": -0.25}
    for metric, axis in zip(("test_loss", "test_pair_accuracy"), axes):
        for family, (prefix, color, marker, label) in FAMILIES.items():
            rows = [systems[f"{prefix}{n}"] for n in photons]
            if metric not in rows[0]:
                continue
            means = [r[metric]["mean"] for r in rows]
            errors = [r[metric].get("std", 0.0) for r in rows]
            axis.errorbar(
                photons + offsets[family],
                means,
                yerr=errors,
                fmt=marker,
                color=color,
                mfc="none" if family == "paper" else color,
                capsize=3,
                label=label,
                linestyle="-" if family == "photonic" else "none",
            )
        for row in report["systems"]:
            if not row["system"].startswith("classical"):
                continue
            dimension, width = (
                row["embedding_dimension"],
                int(row["system"].split("h = ")[1]),
            )
            matched = [n for n in photons if math.comb(6, n) == dimension]
            axis.errorbar(
                np.asarray(matched) + 0.15 + 0.08 * (width - 1),
                [row[metric]["mean"]] * len(matched),
                yerr=[row[metric]["std"]] * len(matched),
                fmt="D",
                color=CLASSICAL_COLORS.get(width, "#E64B35"),
                capsize=3,
                label=f"classical d = {dimension}, h = {width} ({row['trainable_parameters']} params)",
            )
        floor = systems["raw-feature floor"][metric]["mean"]
        if metric == "test_pair_accuracy":
            axis.axhline(
                floor, color="0.4", ls="--", lw=1, label="raw features, no training"
            )
        else:
            # The floor (~0.057) is far above every trained model; state it instead of
            # drawing it so the trained models stay readable.
            axis.text(
                0.02,
                0.97,
                f"raw features, no training: test loss {floor:.4f} (off scale)",
                transform=axis.transAxes,
                fontsize=7,
                va="top",
                color="0.3",
            )
        axis.set_xticks(photons, [f"n = {n}\nd = {math.comb(6, n)}" for n in photons])
        axis.set_xlabel("photon number n; classical at matched d")
    axes[0].set_ylim(0, 0.011)  # linear: mean - std < 0 for some classical models
    axes[0].set_ylabel("final test loss (mean +- std, 100 seeds)")
    axes[1].set_ylabel("final test pair accuracy, t = 0.9")
    unique = {}
    for axis in axes:
        handles, labels = axis.get_legend_handles_labels()
        unique |= dict(zip(labels, handles))
    axes[1].legend(unique.values(), unique.keys(), fontsize=7, loc="lower right")
    figure.suptitle(
        "Vowel metric learning: photonic model vs parameter- and dimension-matched classical learner "
        "(same data, loss, schedule; lr tuned on validation)",
        fontsize=9,
    )
    figure.subplots_adjust(bottom=0.22)
    save_figure(
        figure,
        "p5_fair_comparison",
        sweep_dir,
        "fair comparison, simulation, 100 seeds (paper stored logs: partially commensurable)",
    )


if __name__ == "__main__":
    main()
