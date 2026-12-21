"""Fig. 8: robustness to shots, TBU loss, phase noise and photon distinguishability.

Usage (from the paper folder)::

    python utils/plot_fig8_robustness.py --sweeps results/sweep_index.json

Reads the ``fig8a`` ... ``fig8d`` sweeps (MNIST, n = 3, m = l = 12, 5 repetitions).
Grey hollow markers are the paper's values read off Fig. 8.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path[:0] = [str(Path(__file__).resolve().parents[i]) for i in (1, 3)]

from lib.reporting import (  # noqa: E402
    PAPER_FIG8,
    PAPER_GREY,
    load_sweep_index,
    save_figure,
    scope_label,
    scope_note,
    style_axes,
    sweep_metrics,
)

PANELS = (
    ("fig8a", "shots", "(a) Shots per kernel entry M", True),
    ("fig8b", "tbu_loss", "(b) Per-TBU power loss κ_TBU", False),
    ("fig8c", "phase_noise", "(c) Phase error σ (rad)", False),
    ("fig8d", "v_hom", "(d) HOM visibility V_HOM", False),
)


def main(argv: list[str] | None = None) -> int:
    index = load_sweep_index(argv, __doc__.splitlines()[0])
    figure, axes_grid = plt.subplots(2, 2, figsize=(10, 7.5))
    used = []
    for axes, (role, key, label, log_x) in zip(axes_grid.flat, PANELS):
        used.append(index[role])
        rows = sorted(sweep_metrics(index[role])["summary"], key=lambda r: r[key])
        settings = [r[key] for r in rows]
        axes.errorbar(
            settings,
            [100 * r["test_accuracy_mean"] for r in rows],
            yerr=[100 * r["test_accuracy_std"] for r in rows],
            color="#257de0",
            marker="o",
            linewidth=2,
            capsize=3,
            label="Reproduced",
        )
        axes.plot(
            settings,
            [PAPER_FIG8[key][s] for s in settings],
            linestyle="none",
            marker="o",
            markerfacecolor="none",
            markeredgecolor=PAPER_GREY,
            markersize=9,
            label="Paper (figure-read)",
        )
        if log_x:
            axes.set_xscale("log")
        axes.set_xlabel(label)
        axes.set_ylabel("Test accuracy (%)")
        style_axes(axes)
    handles, labels = axes_grid.flat[0].get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.02),
        ncol=2,
        frameon=False,
    )
    figure.suptitle(
        "Fig. 8: robustness, MNIST, n = 3, m = l = 12 (mean ± std, 5 repetitions)"
    )
    figure.tight_layout(rect=(0, 0.07, 1, 0.97))
    scope_note(figure, f"scope: {scope_label(used[0])}")
    for path in save_figure(figure, "fig8_robustness", used):
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
