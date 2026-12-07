"""Fig. 6: test accuracy against the number of SVM readout points, per photon number.

Usage (from the paper folder)::

    python utils/plot_fig6_readout.py --sweeps results/sweep_index.json

Reads the ``readout`` field of the ``table1_<dataset>_original`` records. Each record
holds several random readout subsets per N_readout; they are averaged within a
repetition first, then mean and std are taken over the 5 repetitions. The readout
protocol is an assumption (see LOG.md, Reproducibility Assessment).
"""

from __future__ import annotations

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
    load_sweep_index,
    photon_line,
    save_figure,
    scope_label,
    scope_note,
    style_axes,
    sweep_metrics,
)


def main(argv: list[str] | None = None) -> int:
    index = load_sweep_index(argv, __doc__.splitlines()[0])
    figure, axes_grid = plt.subplots(2, 2, figsize=(10, 7.5))
    used = []
    for axes, dataset in zip(axes_grid.flat, DATASETS):
        sweep_dir = index[f"table1_{dataset}_original"]
        used.append(sweep_dir)
        per_point: dict[tuple[int, int], list[float]] = {}
        for record in sweep_metrics(sweep_dir)["records"]:
            for entry in record["readout"]:
                per_point.setdefault(
                    (record["n_photons"], entry["n_readout"]), []
                ).append(100 * float(np.mean(entry["test_accuracies"])))
        for n in sorted({n for n, _ in per_point}):
            sizes = sorted(size for nn, size in per_point if nn == n)
            values = [per_point[(n, size)] for size in sizes]
            photon_line(
                axes,
                sizes,
                [np.mean(v) for v in values],
                [np.std(v, ddof=1) for v in values],
                n,
            )
        axes.set_xscale("log")
        axes.set_title(DATASET_LABELS[dataset])
        axes.set_xlabel("Readout points N_readout (log scale)")
        axes.set_ylabel("Test accuracy (%)")
        style_axes(axes)
    handles, labels = axes_grid.flat[0].get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.02),
        ncol=5,
        frameon=False,
    )
    figure.suptitle(
        "Fig. 6: accuracy against readout points (mean ± std, 5 repetitions)"
    )
    figure.tight_layout(rect=(0, 0.07, 1, 0.97))
    scope_note(
        figure, f"scope: {scope_label(used[0])}; readout protocol assumed (LOG.md)"
    )
    for path in save_figure(figure, "fig6_readout", used):
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
