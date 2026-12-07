"""Fig. 9: effect of the embedding network's depth on MNIST accuracy.

Usage (from the paper folder)::

    python utils/plot_fig9_nn_depth.py --sweeps results/sweep_index.json

"No hidden layer" is the ``table1_mnist_original`` sweep; one and two hidden layers of
256 units come from ``fig9``. Grey hollow markers are the paper's values read off Fig. 9.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path[:0] = [str(Path(__file__).resolve().parents[i]) for i in (1, 3)]

from lib.reporting import (  # noqa: E402
    PAPER_FIG9,
    PAPER_GREY,
    PHOTON_COLORS,
    PHOTON_MARKERS,
    load_sweep_index,
    mean_std_by,
    save_figure,
    scope_label,
    scope_note,
    style_axes,
    sweep_metrics,
)

VARIANTS = ("No hidden layer", "One hidden layer", "Two hidden layers")


def main(argv: list[str] | None = None) -> int:
    index = load_sweep_index(argv, __doc__.splitlines()[0])
    records = sweep_metrics(index["table1_mnist_original"])["records"]
    records += sweep_metrics(index["fig9"])["records"]
    stats = mean_std_by(
        records,
        key=lambda r: (len(r["hidden_dims"]), r["n_photons"]),
        value=lambda r: r["test_accuracy"],
    )
    figure, axes = plt.subplots(figsize=(9, 5))
    for depth in range(3):
        for n in range(1, 6):
            x = depth * 6 + n
            mean, std = stats[(depth, n)]
            axes.errorbar(
                x,
                mean,
                yerr=std,
                color=PHOTON_COLORS[n - 1],
                marker=PHOTON_MARKERS[n - 1],
                markersize=7,
                capsize=3,
                label=f"n = {n}" if depth == 0 else None,
            )
            axes.plot(
                x,
                PAPER_FIG9[depth][n - 1],
                marker="o",
                markerfacecolor="none",
                markeredgecolor=PAPER_GREY,
                markersize=10,
                linestyle="none",
                label="Paper (figure-read)" if depth == 0 and n == 1 else None,
            )
    axes.set_xticks([depth * 6 + 3 for depth in range(3)], VARIANTS)
    axes.set_ylabel("Test accuracy (%)")
    axes.legend(frameon=False, ncol=3, loc="lower left")
    style_axes(axes)
    axes.set_title(
        "Fig. 9: embedding-network depth, MNIST, m = l = 12 (mean ± std, 5 reps)"
    )
    scope_note(figure, f"scope: {scope_label(index['fig9'])}")
    figure.tight_layout()
    for path in save_figure(
        figure, "fig9_nn_depth", [index["table1_mnist_original"], index["fig9"]]
    ):
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
