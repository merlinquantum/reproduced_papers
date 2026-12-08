"""Plot the S2 learning-rate sweep: validation PPL after training per method and learning rate.

Usage (from the paper folder)::

    python utils/plot_s2_lr_tuning.py --sweep-dir outdir/sweep_s2_lr_tuning --results-dir results

Writes ``s2_lr_tuning.png`` into the sweep directory and ``--results-dir``.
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
from s2_results import SCOPE_LABEL, lr_tuning_statistics

METHOD_LABELS = {
    "cayley": "Cayley 2Q (864 params)",
    "lora_r1": "LoRA r=1 (2,112)",
    "diagonal": "diagonal (576)",
    "unconstrained": "unconstrained 4x4 BDU (2,304)",
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sweep-dir", type=Path, required=True)
    parser.add_argument("--results-dir", type=Path, required=True)
    args = parser.parse_args()

    stats = lr_tuning_statistics(args.sweep_dir)
    befores = {round(row["before"], 10) for row in stats["rows"]}
    if len(befores) != 1:
        raise ValueError(f"sweep runs disagree on the untrained PPL: {sorted(befores)}")
    before = befores.pop()

    apply_style()
    figure, axis = plt.subplots(figsize=(7.5, 4))
    axis.axhline(before, color=TEXT_SECONDARY, linewidth=1, linestyle="--")
    axis.text(
        1e-2,
        before,
        "untrained",
        color=TEXT_SECONDARY,
        fontsize=8,
        ha="right",
        va="bottom",
    )
    for color, (method, label) in zip(
        SERIES_COLORS, METHOD_LABELS.items(), strict=True
    ):
        rows = [row for row in stats["rows"] if row["method"] == method]
        axis.plot(
            [row["lr"] for row in rows],
            [row["after"] for row in rows],
            color=color,
            marker="o",
            markersize=5,
            label=label,
        )
    axis.set_xscale("log")
    axis.set_xlabel("learning rate")
    axis.set_ylabel("WikiText-2 validation word PPL after training")
    axis.ticklabel_format(axis="y", useOffset=False)
    axis.set_title(
        "S2 learning-rate sweep, layer 9 up_proj, bfloat16, 20M tokens", fontsize=10
    )
    axis.legend(frameon=False, fontsize=8)
    figure.tight_layout(rect=(0, 0.04, 1, 1))
    add_scope_label(figure, SCOPE_LABEL)
    for path in save_figure(
        figure, "s2_lr_tuning.png", [args.sweep_dir, args.results_dir]
    ):
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
