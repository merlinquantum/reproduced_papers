"""Plot the worker scaling of the MerLin workload, built on the paper's Fig. 5.

Usage (from the repository root)::

    python papers/DQuLearn/utils/plot_photonic_scaling.py

Reads ``results/photonic_worker_scaling.json`` (built by
``build_photonic_scaling.py``) and ``results/worker_scaling.json`` (built by
``build_results.py``). Saves two figures:

- ``photonic_worker_scaling.png``: MerLin workers alone, Fig. 5's panels: (a)
  runtime of one epoch and (b) circuits per second, with 1, 2 and 4 workers,
  against the size of the photonic circuit (2, 3 and 4 photons, counterparts of
  QuClassi's 5, 7 and 9 qubits), 60 training samples per epoch.
- ``photonic_vs_qubit_scaling.png``: qubit reproduction (5 and 7 qubits, 1
  layer) against MerLin workers, epoch time relative to one worker, with (a) 2
  and (b) 4 workers. Absolute times differ by one to two orders of magnitude, so
  only the relative time is compared; bars are means of 3 seeds.

In the first figure, bars are means of 3 seeds.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from plot_style import apply_style, grouped_bars, save, scope_note

WORKERS = (1, 2, 4)
WORKER_LABELS = ("one worker", "two workers", "four workers")
SOURCE_LABELS = ("qubit reproduction", "MerLin workers")


XLABEL = "photonic circuit (QuClassi counterpart: 5, 7, 9 qubits)"


def _circuit_groups(merlin: dict) -> list[str]:
    return [
        f"{cell['photons']} photons\n{cell['modes']} modes" for cell in merlin["cells"]
    ]


def _merlin_bars(merlin: dict, metric: str) -> list:
    return [[cell[metric][str(w)]["mean"] for cell in merlin["cells"]] for w in WORKERS]


def _qubit_ratios(qubit: dict, merlin: dict, workers: int) -> list[list[float]]:
    """Per-repetition epoch time with ``workers`` over one worker at each counterpart
    width, 1 layer; empty where no qubit run exists (9 qubits)."""
    index = WORKERS.index(workers)
    ratios = []
    for cell in merlin["cells"]:
        key = f"{cell['qubit_counterpart']}q/manager_per_circuit/L1"
        if key not in qubit["cells"]:
            ratios.append([])
            continue
        epoch = qubit["cells"][key]["epoch_seconds"]
        reference = epoch[0]["by_repetition"]
        candidate = epoch[index]["by_repetition"]
        ratios.append([candidate[r] / reference[r] for r in sorted(reference)])
    return ratios


def _mean(runs: list[float]) -> float:
    return sum(runs) / len(runs) if runs else float("nan")


def _merlin_ratios(merlin: dict, workers: int) -> list[list[float]]:
    return [
        [
            c / r
            for c, r in zip(
                cell["epoch_seconds"][str(workers)]["by_seed"],
                cell["epoch_seconds"]["1"]["by_seed"],
                strict=True,
            )
        ]
        for cell in merlin["cells"]
    ]


def plot_merlin(merlin: dict):
    """MerLin workers alone, on Fig. 5's panels."""
    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.6))
    groups = _circuit_groups(merlin)
    xlabel = XLABEL
    grouped_bars(axes[0], groups, _merlin_bars(merlin, "epoch_seconds"), WORKER_LABELS)
    grouped_bars(
        axes[1], groups, _merlin_bars(merlin, "circuits_per_second"), WORKER_LABELS
    )
    axes[0].set(title="(a) runtime", xlabel=xlabel, ylabel="runtime (s)")
    axes[1].set(
        title="(b) circuits per second", xlabel=xlabel, ylabel="circuits per second"
    )
    axes[0].legend(loc="upper left")
    fig.subplots_adjust(wspace=0.28, bottom=0.3, top=0.9)
    scope_note(
        fig,
        "MerLin workers simulate the photonic model (24, 60 and 112 circuits per sample, "
        "exact probabilities) through the DQuLearn manager, one client, one epoch of 60 "
        "training samples. "
        f"Bars = mean of 3 seeds. Scope: {merlin['scope']}.",
    )
    return fig


def plot_comparison(qubit: dict, merlin: dict):
    """Epoch time relative to one worker: qubit reproduction against MerLin workers."""
    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.6), sharey=True)
    groups = _circuit_groups(merlin)
    for ax, workers, panel in zip(axes, (2, 4), ("a", "b"), strict=True):
        qubit_runs = _qubit_ratios(qubit, merlin, workers)
        merlin_runs = _merlin_ratios(merlin, workers)
        means = [[_mean(r) for r in qubit_runs], [_mean(r) for r in merlin_runs]]
        grouped_bars(ax, groups, means, SOURCE_LABELS)
        ax.set(
            title=f"({panel}) {workers} workers",
            xlabel=XLABEL,
        )
    axes[0].set_ylabel("epoch time relative to one worker")
    axes[0].set_ylim(0, 0.8)
    axes[1].legend(loc="upper right")
    fig.subplots_adjust(wspace=0.12, bottom=0.3, top=0.9)
    scope_note(
        fig,
        "Epoch time with 2 or 4 workers divided by the time with one worker, on one laptop "
        "(lower is better). Qubit reproduction: QuClassi's 5- and 7-qubit circuits, 1 layer, "
        "10,000 shots (no 9-qubit run); MerLin workers: the photonic counterpart, exact "
        "probabilities. Bars = mean of 3 seeds, ratios paired by seed.",
    )
    return fig


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--results", type=Path, default=Path(__file__).resolve().parents[1] / "results"
    )
    args = parser.parse_args()
    qubit = json.loads((args.results / "worker_scaling.json").read_text())
    merlin = json.loads((args.results / "photonic_worker_scaling.json").read_text())
    figures = {
        "photonic_worker_scaling": plot_merlin(merlin),
        "photonic_vs_qubit_scaling": plot_comparison(qubit, merlin),
    }
    for name, fig in figures.items():
        for path in save(fig, name, args.results):
            print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
