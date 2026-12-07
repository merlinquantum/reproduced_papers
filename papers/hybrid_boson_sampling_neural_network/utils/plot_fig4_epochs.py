"""Fig. 4: test accuracy after each training epoch, per photon number.

Usage (from the paper folder)::

    python utils/plot_fig4_epochs.py --sweeps results/sweep_index.json

Reads the per-epoch ``history`` of the ``table1_<dataset>_original`` sweeps. The paper
draws polar plots; this figure uses Cartesian axes with the same data (epoch on x).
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
    PHOTON_COLORS,
    load_sweep_index,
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
        curves: dict[int, list[list[float]]] = {}
        for record in sweep_metrics(sweep_dir)["records"]:
            curves.setdefault(record["n_photons"], []).append(
                [100 * step["test_accuracy"] for step in record["history"]]
            )
        for n, runs in sorted(curves.items()):
            values = np.array(runs)
            epochs = np.arange(1, values.shape[1] + 1)
            mean, std = values.mean(axis=0), values.std(axis=0, ddof=1)
            axes.plot(
                epochs, mean, color=PHOTON_COLORS[n - 1], linewidth=2, label=f"n = {n}"
            )
            axes.fill_between(
                epochs,
                mean - std,
                mean + std,
                color=PHOTON_COLORS[n - 1],
                alpha=0.15,
                linewidth=0,
            )
        axes.set_title(DATASET_LABELS[dataset])
        axes.set_xlabel("Epoch (one full-batch Adam step)")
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
        "Fig. 4: test accuracy during training (mean ± std band, 5 repetitions)"
    )
    figure.tight_layout(rect=(0, 0.07, 1, 0.97))
    scope_note(figure, f"scope: {scope_label(used[0])}")
    for path in save_figure(figure, "fig4_epochs", used):
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
