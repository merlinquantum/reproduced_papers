"""Plot Table III accuracies and the QCNNFS precision/shot dependence.

Usage (from the paper folder)::

    python utils/plot_table3.py --original outdir/<table3 original sweep> \
        [--classical outdir/<table3 classical sweep>] [--label paper-accurate]

Reads the sweeps' ``summary.json`` files and writes, to the original sweep
directory and to ``results/``:

* ``table3_accuracy.png``: mean +- std over seeds on the 128-image test
  subsets per (pair, stride), with the paper's Table III values;
* ``table3_noise.png``: full-test-pair accuracy against QAE bits t (exact
  readout) and against readout shots (exact amplitudes);
* ``table3_summary.csv``: every summary cell plotted, for a table view.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PAPER_DIR = Path(__file__).resolve().parents[1]
# Reference categorical palette (dataviz skill, light mode), fixed slot order.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
TEXT, GRID = "#1f1f1f", "#e3e3e3"
STRIDES = ["1-1", "1-2", "2-1"]
PAIRS = ["6-9", "3-6"]


def _cells(summary: dict) -> dict:
    return {
        (
            r["pair"],
            r["stride"],
            r["model"],
            r["split"],
            str(r["qae_bits"]),
            str(r["shots"]),
        ): r
        for r in summary["summary"]
    }


def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GRID)
    ax.tick_params(colors=TEXT, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_accuracy(
    original: dict, classical: dict | None, label: str, path: Path
) -> list[list]:
    cells = _cells(original)
    extra = _cells(classical) if classical else {}
    split = "test_subset"
    series = [
        (
            "Linear CPNN = exact QCNNFS",
            lambda p, s: cells[(p, s, "qcnnfs", split, "exact", "exact")],
        ),
        (
            "QCNNFS, t = 8, exact readout",
            lambda p, s: cells[(p, s, "qcnnfs", split, "8", "exact")],
        ),
        (
            "QCNNFS, exact QAE, 1000 shots",
            lambda p, s: cells[(p, s, "qcnnfs", split, "exact", "1000")],
        ),
    ]
    if classical:
        series += [
            (
                "Logistic regression (B2)",
                lambda p, s: extra[(p, "n/a", "logistic", split, "n/a", "n/a")],
            ),
            (
                "LeakyReLU CPNN (B3)",
                lambda p, s: extra[(p, s, "leaky_relu_cpnn", split, "n/a", "n/a")],
            ),
        ]
    paper = original["paper_table3_percent"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    width = 0.8 / len(series)
    rows = []
    for ax, pair in zip(axes, PAIRS):
        for i, (name, get) in enumerate(series):
            xs = [k + (i - (len(series) - 1) / 2) * width for k in range(len(STRIDES))]
            means = [100 * get(pair, s)["mean"] for s in STRIDES]
            stds = [100 * get(pair, s)["std"] for s in STRIDES]
            ax.bar(
                xs,
                means,
                width * 0.9,
                yerr=stds,
                color=SERIES[i],
                label=name,
                error_kw={"elinewidth": 1, "ecolor": TEXT, "capsize": 2},
            )
            rows += [
                [pair, s, name, m, sd, get(pair, s)["n"]]
                for s, m, sd in zip(STRIDES, means, stds)
            ]
        ax.scatter(
            range(len(STRIDES)),
            [paper[pair][s] for s in STRIDES],
            marker="D",
            s=40,
            color=TEXT,
            zorder=5,
            label="Paper, Table III",
        )
        rows += [[pair, s, "Paper, Table III", paper[pair][s], "", ""] for s in STRIDES]
        ax.axhline(50, color=GRID, linewidth=1, linestyle="--")
        ax.set_xticks(
            range(len(STRIDES)), [f"({s.replace('-', ', ')})" for s in STRIDES]
        )
        ax.set_xlabel("Stride (conv s, pool s')", color=TEXT)
        ax.set_title(f"Digits {pair.replace('-', ' vs ')}", color=TEXT, fontsize=11)
        ax.set_ylim(40, 101)
        _style(ax)
    axes[0].set_ylabel("Accuracy on 128 test images (%)", color=TEXT)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=9)
    fig.suptitle(
        f"Table III reproduction: mean ± std over seeds ({label})",
        color=TEXT,
        fontsize=12,
    )
    fig.tight_layout(rect=(0, 0.14, 1, 0.95))
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return rows


def _exact_position(grid: list[int], key: int) -> float:
    """x position of the exact-limit marker, one step beyond the last grid value."""
    return grid[-1] + 2 if key == 4 else grid[-1] * 10


def plot_noise(original: dict, label: str, path: Path) -> list[list]:
    cells = _cells(original)
    split = "test"
    qae = sorted(
        {
            int(k[4])
            for k in cells
            if k[2] == "qcnnfs" and k[4] != "exact" and k[5] == "exact"
        }
    )
    shots = sorted(
        {
            int(k[5])
            for k in cells
            if k[2] == "qcnnfs" and k[5] != "exact" and k[4] == "exact"
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    rows = []
    for i, (pair, stride) in enumerate((p, s) for p in PAIRS for s in STRIDES):
        name = f"{pair}, stride ({stride.replace('-', ', ')})"
        exact = 100 * cells[(pair, stride, "qcnnfs", split, "exact", "exact")]["mean"]
        style = {
            "color": SERIES[i],
            "linewidth": 2,
            "marker": "o",
            "markersize": 5,
            "linestyle": "-" if pair == "6-9" else "--",
        }
        for ax, grid, key in ((axes[0], qae, 4), (axes[1], shots, 5)):
            values = [
                cells[
                    (
                        pair,
                        stride,
                        "qcnnfs",
                        split,
                        str(v) if key == 4 else "exact",
                        "exact" if key == 4 else str(v),
                    )
                ]
                for v in grid
            ]
            ax.plot(grid, [100 * v["mean"] for v in values], label=name, **style)
            ax.scatter(
                [_exact_position(grid, key)], [exact], color=SERIES[i], marker="*", s=60
            )
            rows += [
                [
                    pair,
                    stride,
                    "qae_bits" if key == 4 else "shots",
                    g,
                    100 * v["mean"],
                    100 * v["std"],
                    v["n"],
                ]
                for g, v in zip(grid, values)
            ]
        rows.append([pair, stride, "exact", "", exact, "", ""])
    axes[0].set_xlabel("QAE evaluation qubits t (exact readout)", color=TEXT)
    axes[1].set_xlabel("FC readout shots (exact amplitudes)", color=TEXT)
    axes[1].set_xscale("log")
    axes[0].set_ylabel("Accuracy on full test pair (%)", color=TEXT)
    for ax in axes:
        ax.axhline(50, color=GRID, linewidth=1, linestyle="--")
        _style(ax)
    axes[0].set_xticks([*qae, _exact_position(qae, 4)], [*map(str, qae), "exact"])
    axes[1].set_xticks([*shots, _exact_position(shots, 5)], [*map(str, shots), "exact"])
    axes[1].minorticks_off()
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=9)
    fig.suptitle(
        f"QCNNFS accuracy against estimation precision and shots ({label})",
        color=TEXT,
        fontsize=12,
    )
    fig.tight_layout(rect=(0, 0.14, 1, 0.95))
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--classical", type=Path)
    parser.add_argument("--label", default="paper-accurate")
    args = parser.parse_args(argv)
    original = json.loads((args.original / "summary.json").read_text())
    classical = (
        json.loads((args.classical / "summary.json").read_text())
        if args.classical
        else None
    )
    results = PAPER_DIR / "results"
    results.mkdir(exist_ok=True)
    for out_dir in (args.original, results):
        accuracy_rows = plot_accuracy(
            original, classical, args.label, out_dir / "table3_accuracy.png"
        )
        noise_rows = plot_noise(original, args.label, out_dir / "table3_noise.png")
        with (out_dir / "table3_summary.csv").open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(
                [
                    "figure",
                    "pair",
                    "stride",
                    "series_or_setting",
                    "value",
                    "mean_pct",
                    "std_pct",
                    "n",
                ]
            )
            for row in accuracy_rows:
                writer.writerow(["accuracy", row[0], row[1], row[2], "", *row[3:]])
            for row in noise_rows:
                writer.writerow(["noise", *row])
        print(
            f"wrote {out_dir / 'table3_accuracy.png'}, table3_noise.png, table3_summary.csv"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
