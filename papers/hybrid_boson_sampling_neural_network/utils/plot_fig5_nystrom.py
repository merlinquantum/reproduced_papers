"""Fig. 5: test accuracy against the number of Nystrom landmarks, per photon number.

Usage (from the paper folder)::

    python utils/plot_fig5_nystrom.py --sweeps results/sweep_index.json

Reads the ``fig5_<dataset>`` sweeps (5 repetitions per point).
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
        sweep_dir = index[f"fig5_{dataset}"]
        used.append(sweep_dir)
        summary = sweep_metrics(sweep_dir)["summary"]
        for n in sorted({row["n_photons"] for row in summary}):
            rows = sorted(
                (r for r in summary if r["n_photons"] == n),
                key=lambda r: r["n_landmarks"],
            )
            photon_line(
                axes,
                [r["n_landmarks"] for r in rows],
                [100 * r["test_accuracy_mean"] for r in rows],
                [100 * r["test_accuracy_std"] for r in rows],
                n,
            )
        axes.set_title(f"{DATASET_LABELS[dataset]} (m = l = {summary[0]['n_modes']})")
        axes.set_xlabel("Nyström landmarks N_Nys")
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
    figure.suptitle("Fig. 5: Nyström-approximated training (mean ± std, 5 repetitions)")
    figure.tight_layout(rect=(0, 0.07, 1, 0.97))
    scope_note(figure, f"scope: {scope_label(used[0])}")
    for path in save_figure(figure, "fig5_nystrom", used):
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
