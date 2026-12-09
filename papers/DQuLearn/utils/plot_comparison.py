"""Plot the fair comparison: accuracy against a classical model, epoch time against
simpler execution paths.

Usage (from the repository root)::

    python papers/DQuLearn/utils/plot_comparison.py

Reads ``results/comparison.json`` (built by ``build_comparison.py``). (a) Test
accuracy per digit pair: logistic regression on the same 4 features, the qubit
model and the photonic model (MerLin), both trained by DQuLearn with 2 workers,
and the paper's values. (b) One-epoch time at 5 qubits against the number of
layers: the DQuLearn manager with 4 workers, compiling each circuit or with
compilation cached, a plain process pool with 4 workers, and each sample's
circuits run as one batch in a single process. Bars are means of 3 seeds. Saves
``results/comparison.png``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from plot_style import INK, apply_style, grouped_bars, save, scope_note

PAIRS = ("3/9", "3/8", "3/6", "1/5")
ACCURACY_SYSTEMS = (
    ("logistic", "logistic regression"),
    ("qubit_dqulearn", "qubit model, 2 workers"),
    ("photonic_dqulearn", "photonic model (MerLin), 2 workers"),
)
LAYERS = (1, 2, 3)
EXECUTION_PATHS = (
    ("manager_per_circuit/w4", "manager, 4 workers, compiling each circuit"),
    ("pool/w4", "process pool, 4 workers"),
    ("manager_cached/w4", "manager, 4 workers, compilation cached"),
    ("batched/w1", "one process, each sample as a batch"),
)


def _accuracy(comparison: dict) -> tuple[list, list, list]:
    """Bar heights, per-seed values (none for the paper) and labels."""
    accuracy = comparison["accuracy"]
    cells = [
        [accuracy["systems"][key]["pairs"][pair] for pair in PAIRS]
        for key, _ in ACCURACY_SYSTEMS
    ]
    means = [[cell["mean"] for cell in row] for row in cells]
    means.append([accuracy["paper"][pair] for pair in PAIRS])
    seeds = [[cell["values"] for cell in row] for row in cells]
    labels = [label for _, label in ACCURACY_SYSTEMS] + ["paper"]
    return means, seeds, labels


def _seed_dots(ax, seeds: list, n_series: int) -> None:
    """One dot per seed on each bar, at grouped_bars' positions."""
    width = 0.8 / n_series
    for i, row in enumerate(seeds):
        for g, values in enumerate(row):
            x = g - 0.4 + width * (i + 0.5)
            ax.scatter(
                [x] * len(values),
                values,
                s=9,
                color=INK,
                edgecolor="white",
                linewidth=0.5,
                zorder=3,
            )


def _epoch_seconds(comparison: dict) -> tuple[list, list]:
    cells = comparison["worker_scaling"]["epoch_seconds"]
    means = []
    for key, _ in EXECUTION_PATHS:
        execution, workers = key.split("/")
        means.append(
            [cells[f"5q/{execution}/{workers}/l{layers}"]["mean"] for layers in LAYERS]
        )
    return means, [label for _, label in EXECUTION_PATHS]


def plot(comparison: dict):
    """Accuracy against a classical model (a), epoch time against simpler paths (b)."""
    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.4))
    accuracy, seeds, accuracy_labels = _accuracy(comparison)
    grouped_bars(axes[0], PAIRS, accuracy, accuracy_labels)
    _seed_dots(axes[0], seeds, len(accuracy_labels))
    axes[0].set(
        title="(a) test accuracy",
        xlabel="digit pair",
        ylabel="test accuracy (%)",
        ylim=(0, 100),
    )
    axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    epoch, epoch_labels = _epoch_seconds(comparison)
    grouped_bars(axes[1], LAYERS, epoch, epoch_labels)
    axes[1].set(
        title="(b) epoch time, 5 qubits",
        xlabel="number of layers",
        ylabel="runtime (s)",
    )
    axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=1)
    fig.subplots_adjust(wspace=0.28, bottom=0.42, top=0.92)
    scope_note(
        fig,
        "One laptop CPU, simulation; bars = mean of 3 seeds. (a) Dots = the 3 seeds; "
        "4 PCA features (QuClassi's preprocessing), 25 epochs; logistic regression on the "
        "same features; one photonic initialization in three fails on every pair; paper "
        "values from its text. (b) The paper's circuit counts, "
        "10,000 shots; the paper's workers compile each circuit (its Fig. 1).",
    )
    return fig


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--results", type=Path, default=Path(__file__).resolve().parents[1] / "results"
    )
    args = parser.parse_args()
    comparison = json.loads((args.results / "comparison.json").read_text())
    for path in save(plot(comparison), "comparison", args.results):
        print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
