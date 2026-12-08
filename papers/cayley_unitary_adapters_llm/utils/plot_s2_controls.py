"""Plot the S2 fixed-control results against the paper (relative PPL change vs backbone).

Usage (from the paper folder)::

    python utils/plot_s2_controls.py --sweep-dir outdir/sweep_s2_controls --results-dir results

Writes ``s2_controls.png`` into the sweep directory and ``--results-dir``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from s2_plot_style import (
    SERIES_COLORS,
    TEXT_SECONDARY,
    add_scope_label,
    apply_style,
    save_figure,
)
from s2_results import control_statistics

KIND_ORDER = [
    "identity",
    "signed_permutation",
    "random_gaussian",
    "random_orthogonal",
    "random_permutation",
]
KIND_LABELS = {
    "identity": "identity",
    "signed_permutation": "signed\npermutation",
    "random_gaussian": "random\nGaussian",
    "random_orthogonal": "random\northogonal",
    "random_permutation": "random\npermutation",
}
SCOPE = "substitute backbone · fixed maps (no training) · 3 fixed seeds for random kinds · error bars: s.d."


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sweep-dir", type=Path, required=True)
    parser.add_argument("--results-dir", type=Path, required=True)
    args = parser.parse_args()

    stats = control_statistics(args.sweep_dir)
    backbone = stats["backbone_test_ppl"]

    apply_style()
    figure, axis = plt.subplots(figsize=(8, 4))
    width = 0.36
    positions = range(len(KIND_ORDER))
    for offset, (label, color, key) in zip(
        (-width / 2 - 0.01, width / 2 + 0.01),
        (
            ("ours", SERIES_COLORS[0], "relative_change"),
            ("paper (ED Table 2)", SERIES_COLORS[1], "paper_relative_change"),
        ),
        strict=True,
    ):
        heights = [stats["kinds"][kind][key] * 100 for kind in KIND_ORDER]
        errors = None
        if key == "relative_change":
            errors = [
                0
                if stats["kinds"][kind]["sd"] is None
                else stats["kinds"][kind]["sd"] / backbone * 100
                for kind in KIND_ORDER
            ]
        axis.bar(
            [p + offset for p in positions],
            heights,
            width,
            color=color,
            label=label,
            yerr=errors,
            error_kw={"ecolor": TEXT_SECONDARY, "elinewidth": 1, "capsize": 3},
        )
        label_offsets = errors if errors is not None else [0] * len(heights)
        for position, height, error in zip(
            positions, heights, label_offsets, strict=True
        ):
            axis.text(
                position + offset,
                height + error + 0.4,
                f"{height:+.1f}%",
                ha="center",
                fontsize=8,
                color=TEXT_SECONDARY,
            )

    axis.axhline(0, color=TEXT_SECONDARY, linewidth=1)
    axis.set_xticks(list(positions), [KIND_LABELS[kind] for kind in KIND_ORDER])
    axis.set_ylabel("WikiText-2 test PPL change vs backbone (%)")
    axis.set_title(
        f"S2 fixed controls on layer 9 up_proj (ours: backbone {backbone:.2f}; paper: 35.21)",
        fontsize=10,
    )
    axis.legend(frameon=False)
    figure.tight_layout(rect=(0, 0.04, 1, 1))
    add_scope_label(figure, SCOPE)
    for path in save_figure(
        figure, "s2_controls.png", [args.sweep_dir, args.results_dir]
    ):
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
