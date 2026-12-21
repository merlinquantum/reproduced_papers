"""Plot the S2 learning curve of one adapter-training run (WikiText PPL and held-out CE).

Usage (from the paper folder)::

    python utils/plot_s2_learning_curve.py --run-dir outdir/run_20261201-091215 --results-dir results

Writes ``s2_learning_curve.png`` into the run directory and ``--results-dir``.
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
from s2_results import SCOPE_LABEL, learning_curve_statistics

GAIN_THRESHOLD = (
    0.005  # pre-registered: a gain needs PPL more than 0.5% below untrained
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--results-dir", type=Path, required=True)
    args = parser.parse_args()

    curve = learning_curve_statistics(args.run_dir)
    tokens_per_step = curve["tokens_seen"] / curve["optimizer_steps"]
    steps = (
        [0] + [point["step"] for point in curve["curve"]] + [curve["optimizer_steps"]]
    )
    ppls = (
        [curve["before"]]
        + [point["ppl"] for point in curve["curve"]]
        + [curve["after"]]
    )
    tokens_m = [step * tokens_per_step / 1e6 for step in steps]

    apply_style()
    figure, (ppl_axis, ce_axis) = plt.subplots(1, 2, figsize=(10, 3.8))

    before = curve["before"]
    ppl_axis.axhspan(before * (1 - GAIN_THRESHOLD), before, color="#efefef", zorder=0)
    ppl_axis.axhline(before, color=TEXT_SECONDARY, linewidth=1, linestyle="--")
    ppl_axis.text(
        tokens_m[-1],
        before,
        "untrained",
        color=TEXT_SECONDARY,
        fontsize=8,
        ha="right",
        va="bottom",
    )
    ppl_axis.text(
        tokens_m[-1],
        before * (1 - GAIN_THRESHOLD),
        "gain threshold (-0.5%)",
        color=TEXT_SECONDARY,
        fontsize=8,
        ha="right",
        va="bottom",
    )
    ppl_axis.plot(tokens_m, ppls, color=SERIES_COLORS[0], marker="o", markersize=4)
    ppl_axis.set_xlabel("training tokens (millions)")
    ppl_axis.set_ylabel("WikiText-2 validation word PPL")
    ppl_axis.set_title("Learned Cayley 2Q adapter: WikiText PPL", fontsize=10)

    heldout_steps = [
        point["step"] * tokens_per_step / 1e6 for point in curve["heldout"]
    ]
    heldout_ce = [point["heldout_ce"] for point in curve["heldout"]]
    ce_axis.plot(
        heldout_steps, heldout_ce, color=SERIES_COLORS[0], marker="o", markersize=3
    )
    ce_axis.set_xlabel("training tokens (millions)")
    ce_axis.set_ylabel("held-out training-mix CE (nats)")
    ce_axis.set_title("Same run: held-out distillation-mix loss", fontsize=10)
    ce_axis.ticklabel_format(axis="y", useOffset=False)

    figure.suptitle(
        "S2 run C1, layer 9 up_proj, float32, lr 0.003 (paper: 35.21 -> 34.89, -0.9%)",
        fontsize=11,
    )
    figure.tight_layout(rect=(0, 0.04, 1, 1))
    add_scope_label(figure, SCOPE_LABEL)
    for path in save_figure(
        figure, "s2_learning_curve.png", [args.run_dir, args.results_dir]
    ):
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
