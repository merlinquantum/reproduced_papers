"""Fig. 2: test accuracy against photon number, with the paper's classical baselines.

Usage (from the paper folder)::

    python utils/plot_fig2_photons.py --sweeps results/sweep_index.json

Reads ``table1_<dataset>_original`` and ``table1_<dataset>_classical`` sweeps and saves
``fig2_photons.png`` into ``results/`` and into every source sweep directory.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path[:0] = [str(Path(__file__).resolve().parents[i]) for i in (1, 3)]

from lib.reporting import (  # noqa: E402
    DATASET_LABELS,
    DATASETS,
    PAPER_FIG2,
    PAPER_GREY,
    load_sweep_index,
    mean_std_by,
    save_figure,
    scope_label,
    scope_note,
    style_axes,
    sweep_metrics,
)

# Categorical slots 2, 3 and 5 of the reference palette, in fixed order.
BASELINE_STYLE = {
    "paper_linear": ("Linear SVM", "#f47230", "--"),
    "paper_sigmoid": ("Sigmoid SVM", "#00b894", "-."),
    "paper_nn": ("NN (paper's 'CNN')", "#ee7fac", ":"),
}
QUANTUM_COLOR = "#1b64be"


def main(argv: list[str] | None = None) -> int:
    index = load_sweep_index(argv, __doc__.splitlines()[0])
    figure, axes_grid = plt.subplots(2, 2, figsize=(10, 7.5))
    used = []
    for axes, dataset in zip(axes_grid.flat, DATASETS):
        kernel_dir = index[f"table1_{dataset}_original"]
        baseline_dir = index[f"table1_{dataset}_classical"]
        used += [kernel_dir, baseline_dir]
        stats = mean_std_by(
            sweep_metrics(kernel_dir)["records"],
            key=lambda r: r["n_photons"],
            value=lambda r: r["test_accuracy"],
        )
        photons = list(stats)
        axes.errorbar(
            photons,
            [stats[n][0] for n in photons],
            yerr=[stats[n][1] for n in photons],
            color=QUANTUM_COLOR,
            marker="o",
            linewidth=2,
            capsize=3,
            label="Photonic kernel (reproduced)",
        )
        axes.plot(
            photons,
            PAPER_FIG2[dataset],
            linestyle="none",
            marker="o",
            markerfacecolor="none",
            markeredgecolor=PAPER_GREY,
            markersize=9,
            label="Photonic kernel (paper, figure-read)",
        )
        records = sweep_metrics(baseline_dir)["records"]
        for name, (label, color, style) in BASELINE_STYLE.items():
            value = mean_std_by(
                records, key=lambda r: 0, value=lambda r, k=name: r[k]["test_accuracy"]
            )[0][0]
            axes.axhline(
                value,
                color=color,
                linestyle=style,
                linewidth=2,
                label=f"{label} (reproduced)",
            )
        axes.set_title(DATASET_LABELS[dataset])
        axes.set_xlabel("Number of photons n")
        axes.set_ylabel("Test accuracy (%)")
        axes.set_xticks(photons)
        style_axes(axes)
    handles, labels = axes_grid.flat[0].get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.02),
        ncol=3,
        frameon=False,
    )
    figure.suptitle(
        "Fig. 2: accuracy against photon number (mean ± std, 5 repetitions)"
    )
    figure.tight_layout(rect=(0, 0.11, 1, 0.97))
    scope_note(figure, f"scope: {scope_label(used[0])}; paper markers read off Fig. 2")
    for path in save_figure(figure, "fig2_photons", used):
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
