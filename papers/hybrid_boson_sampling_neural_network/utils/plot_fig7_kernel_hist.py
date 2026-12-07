"""Fig. 7: distributions of trained kernel values for same-class and different-class pairs.

Usage (from the paper folder)::

    python utils/plot_fig7_kernel_hist.py --sweeps results/sweep_index.json [--repetition 0]

Like the paper, one iteration (repetition) with n = 3 is shown per dataset; train and
test pairs are overlaid, diagonal terms excluded, bin width 0.05. The JSD of each
panel is printed in its title next to the paper's value.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path[:0] = [str(Path(__file__).resolve().parents[i]) for i in (1, 3)]

from lib.reporting import (  # noqa: E402
    DATASET_LABELS,
    DATASETS,
    PAPER_FIG7,
    load_sweep_index,
    save_figure,
    scope_note,
    style_axes,
    sweep_metrics,
)

SPLIT_STYLE = {
    "train": ("Training pairs", "#257de0", "-"),
    "test": ("Test pairs", "#f47230", "--"),
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--repetition", type=int, default=0)
    known, rest = parser.parse_known_args(argv)
    index = load_sweep_index(rest, __doc__.splitlines()[0])
    figure, axes_grid = plt.subplots(2, 4, figsize=(16, 7), sharex=True)
    used = []
    for column, dataset in enumerate(DATASETS):
        sweep_dir = index[f"table1_{dataset}_original"]
        used.append(sweep_dir)
        record = next(
            r
            for r in sweep_metrics(sweep_dir)["records"]
            if r["n_photons"] == 3 and r["repetition"] == known.repetition
        )
        for row, kind in enumerate(("same", "different")):
            axes = axes_grid[row, column]
            for split, (label, color, style) in SPLIT_STYLE.items():
                heights = np.asarray(record["separation"][split]["histograms"][kind])
                edges = np.linspace(0.0, 1.0, len(heights) + 1)
                axes.stairs(
                    heights,
                    edges,
                    color=color,
                    linestyle=style,
                    linewidth=2,
                    label=label,
                )
            if row == 0:
                jsd = record["separation"]
                axes.set_title(
                    f"{DATASET_LABELS[dataset]}\nJSD train {jsd['train']['jsd']:.2f}, "
                    f"test {jsd['test']['jsd']:.2f} (paper {PAPER_FIG7[dataset]['jsd']:.2f})",
                    fontsize=9,
                )
            axes.set_ylabel(f"{kind.capitalize()}-class fraction")
            axes.set_xlabel("Kernel value K(x̃_i, x̃_j)")
            style_axes(axes)
    handles, labels = axes_grid[0, 0].get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.02),
        ncol=2,
        frameon=False,
    )
    figure.suptitle(
        f"Fig. 7: kernel-value distributions, n = 3, repetition {known.repetition}"
    )
    figure.tight_layout(rect=(0, 0.07, 1, 0.97))
    scope_note(figure, "one repetition, as in the paper (preliminary for this panel)")
    for path in save_figure(figure, "fig7_kernel_hist", used):
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
