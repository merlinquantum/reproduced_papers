"""Phase 5 figure: paired accuracy differences of the photonic kernel against B1-B4.

Usage (from the paper folder)::

    python utils/plot_fair_comparison.py --comparison results/fair_comparison.json

Reads the structured output of ``utils/compare_fair.py``. One panel per dataset; each
row is a paired comparison (photonic n = 5 minus baseline, or the photonic minus B4
n = 5 - n = 1 gain), shown as mean delta with a +/- 2 SE bar, at C = 1 and at tuned C.
A bar that crosses zero is a tie under the frozen rule; filled markers are differences,
hollow markers ties. Saves ``results/fair_comparison.png`` and a copy in each control
sweep directory listed in the comparison.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[i]) for i in (1, 3)]

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from lib.reporting import (  # noqa: E402
    DATASET_LABELS,
    PAPER_DIR,
    read_json,
    save_figure,
    scope_note,
    style_axes,
)
from matplotlib.lines import Line2D  # noqa: E402

# (claim, second system, axis label), drawn top to bottom.
ROWS = (
    ("C1", "tuned_linear", "C1  vs tuned linear SVM"),
    ("C1", "tuned_rbf", "C1  vs tuned RBF SVM"),
    ("C1", "tuned_sigmoid", "C1  vs tuned sigmoid SVM"),
    ("C2", "B2 tuned_nn", "C2  vs tuned MLP (B2)"),
    ("C2", "B3 gaussian", "C2  vs Gaussian kernel, same embedding (B3)"),
    ("C3", "B4 n=5", "C3  vs distinguishable photons n=5 (B4)"),
    ("C3 gain diff", "B4 gain (n5-n1)", "C3  n5−n1 gain minus B4 gain"),
)
METRIC_STYLE = {
    "C=1": {"color": "#257de0", "marker": "o", "offset": -0.15},
    "tuned C": {"color": "#3d3d3d", "marker": "s", "offset": 0.15},
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--comparison", type=Path, required=True)
    args = parser.parse_args(argv)
    report = read_json(args.comparison)
    blocks = [b for b in report["datasets"] if b["rows"]]

    figure, axes_list = plt.subplots(
        1, len(blocks), figsize=(3.2 * len(blocks) + 2.6, 4.2), sharey=True
    )
    sweep_dirs = []
    for axes, block in zip(axes_list, blocks):
        lookup = {(r["claim"], r["metric"], r["theirs"]): r for r in block["rows"]}
        for position, (claim, theirs, _) in enumerate(ROWS):
            for metric, style in METRIC_STYLE.items():
                row = lookup.get((claim, metric, theirs))
                if row is None:
                    continue
                y = position + style["offset"]
                half_width = 2 * row["se_delta"]
                tie = row["verdict"] == "tie"
                axes.errorbar(
                    row["mean_delta"],
                    y,
                    xerr=half_width,
                    color=style["color"],
                    marker=style["marker"],
                    markersize=6,
                    markerfacecolor="white" if tie else style["color"],
                    markeredgewidth=1.5,
                    linewidth=2,
                    capsize=2,
                )
        axes.axvline(0, color="#8a8a8a", linewidth=1)
        axes.set_title(DATASET_LABELS[block["dataset"]], fontsize=10)
        axes.set_xlabel("paired Δ accuracy (pp), photonic − baseline", fontsize=8)
        style_axes(axes)
        for system in block["systems"]:
            if system["role"] in ("B3", "B4") and system["sweep"]:
                sweep_dirs.append(PAPER_DIR / system["sweep"])
    first = axes_list[0]
    first.set_yticks(range(len(ROWS)))
    first.set_yticklabels([label for *_, label in ROWS], fontsize=8)
    first.invert_yaxis()
    handles = [
        Line2D([], [], color=s["color"], marker=s["marker"], linewidth=2, label=m)
        for m, s in METRIC_STYLE.items()
    ] + [
        Line2D(
            [],
            [],
            color="#3d3d3d",
            marker="o",
            linestyle="",
            label="difference (|Δ| > 2 SE)",
        ),
        Line2D(
            [],
            [],
            color="#3d3d3d",
            marker="o",
            markerfacecolor="white",
            linestyle="",
            label="tie (|Δ| ≤ 2 SE)",
        ),
    ]
    figure.legend(
        handles=handles, loc="upper center", ncol=4, fontsize=8, frameon=False
    )
    figure.tight_layout(rect=(0, 0.02, 1, 0.93))
    scope_note(
        figure,
        "paper-accurate local runs (machine B), 5 paired seeds; bars ±2 SE; "
        "Phase 5 fair comparison",
    )
    for path in save_figure(figure, "fair_comparison", sweep_dirs):
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
