"""Plot the Fig. 6 re-creation: CPNN vs CCNN train and validation loss curves.

Usage (from the paper folder)::

    python utils/plot_fig6.py outdir/<fig6 sweep> [--label paper-accurate]

Reads the sweep's ``losses.csv`` and ``summary.json`` and writes, to the
sweep directory and to ``results/``:

* ``fig6_losses.png``: mean train (solid) and validation (dashed) loss per
  epoch over seeds, with the min-max range over seeds as a band, one panel per (pair, activation);
* ``fig6_summary.csv``: final losses, train-validation gap and test accuracy
  (mean, std, n) per (pair, model, activation), for a table view.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PAPER_DIR = Path(__file__).resolve().parents[1]
# Reference categorical palette (dataviz skill, light mode), fixed slot order.
MODEL_COLORS = {"cpnn": "#257de0", "ccnn": "#f47230"}
MODEL_NAMES = {"cpnn": "CPNN (conv, pool, FC)", "ccnn": "CCNN (conv, conv, FC)"}
TEXT, GRID = "#1f1f1f", "#e3e3e3"


def load_curves(losses_path: Path) -> dict:
    """``{(pair, activation, model, which): {epoch: [loss per seed]}}``."""
    curves: dict = defaultdict(lambda: defaultdict(list))
    with losses_path.open() as handle:
        for row in csv.DictReader(handle):
            for which in ("train", "val"):
                key = (row["pair"], row["activation"], row["model"], which)
                curves[key][int(row["epoch"])].append(float(row[f"{which}_loss"]))
    return curves


def plot(curves: dict, label: str, path: Path) -> None:
    pairs = sorted({k[0] for k in curves}, reverse=True)
    activations = sorted({k[1] for k in curves}, key=lambda a: (a != "none", a))
    fig, axes = plt.subplots(
        len(pairs),
        len(activations),
        figsize=(5.2 * len(activations), 3.6 * len(pairs)),
        sharex=True,
        squeeze=False,
    )
    for row, pair in enumerate(pairs):
        for col, activation in enumerate(activations):
            ax = axes[row][col]
            for model in ("cpnn", "ccnn"):
                for which, linestyle in (("train", "-"), ("val", "--")):
                    series = curves[(pair, activation, model, which)]
                    epochs = sorted(series)
                    means = [statistics.fmean(series[e]) for e in epochs]
                    ax.plot(
                        epochs,
                        means,
                        color=MODEL_COLORS[model],
                        linestyle=linestyle,
                        linewidth=2,
                        label=f"{MODEL_NAMES[model]}, {which}",
                    )
                    # Min-max band over seeds: a +-std band can go below zero
                    # on the log axis.
                    ax.fill_between(
                        epochs,
                        [min(series[e]) for e in epochs],
                        [max(series[e]) for e in epochs],
                        color=MODEL_COLORS[model],
                        alpha=0.15,
                        linewidth=0,
                    )
            title_activation = (
                "linear" if activation == "none" else activation.replace("_", " ")
            )
            ax.set_title(
                f"Digits {pair.replace('-', ' vs ')}, {title_activation}",
                color=TEXT,
                fontsize=10,
            )
            ax.set_yscale("log")
            ax.spines[["top", "right"]].set_visible(False)
            ax.spines[["left", "bottom"]].set_color(GRID)
            ax.tick_params(colors=TEXT, labelsize=9)
            ax.grid(color=GRID, linewidth=0.8)
            if col == 0:
                ax.set_ylabel("Cross-entropy loss", color=TEXT)
            if row == len(pairs) - 1:
                ax.set_xlabel("Epoch", color=TEXT)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False, fontsize=9)
    fig.suptitle(
        f"Fig. 6 re-creation: mean over seeds (band: min-max) at the selected lr ({label})",
        color=TEXT,
        fontsize=12,
    )
    fig.tight_layout(rect=(0, 0.1, 1, 0.95))
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("sweep_dir", type=Path)
    parser.add_argument("--label", default="paper-accurate")
    args = parser.parse_args(argv)
    summary = json.loads((args.sweep_dir / "summary.json").read_text())
    curves = load_curves(args.sweep_dir / summary["losses_path"])
    results = PAPER_DIR / "results"
    results.mkdir(exist_ok=True)
    for out_dir in (args.sweep_dir, results):
        plot(curves, args.label, out_dir / "fig6_losses.png")
        with (out_dir / "fig6_summary.csv").open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(
                ["pair", "model", "activation", "metric", "mean", "std", "n"]
            )
            for r in summary["summary"]:
                writer.writerow(
                    [
                        r["pair"],
                        r["model"],
                        r["activation"],
                        r["metric"],
                        r["mean"],
                        r["std"],
                        r["n"],
                    ]
                )
        print(f"wrote {out_dir / 'fig6_losses.png'} and fig6_summary.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
