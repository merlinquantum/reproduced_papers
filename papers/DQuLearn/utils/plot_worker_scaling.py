"""Plot the worker-scaling result on the axes of the paper's Fig. 5.

Usage (from the repository root)::

    python papers/DQuLearn/utils/plot_worker_scaling.py

Reads ``results/worker_scaling.json`` (built by ``build_results.py``). Top row:
the paper's Fig. 5 values (runtime bars measured on the rendered page; circuits
per second from the text for 1 and 3 layers, from the bars for 2 layers).
Bottom row: the DQuLearn manager with 1, 2 and 4 workers at 5 qubits in this
reproduction, mean of 3 repetitions as bars. (a) runtime of one
epoch, (b) circuits per second, both against the number of layers. Saves
``results/worker_scaling.png``. The MerLin counterpart is ``plot_photonic_scaling.py``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from plot_style import apply_style, grouped_bars, save, scope_note

LAYERS = (1, 2, 3)
WORKERS = (1, 2, 4)
LABELS = ("one worker", "two workers", "four workers")


def _ours(data: dict, metric: str) -> list:
    cells = [
        data["cells"][f"5q/manager_per_circuit/L{layers}"][metric] for layers in LAYERS
    ]
    return [[cell[i]["mean"] for cell in cells] for i in range(len(WORKERS))]


def _paper(data: dict, key: str) -> list:
    values = data["paper"][key]
    return [[values[str(layers)][i] for layers in LAYERS] for i in range(len(WORKERS))]


def plot(data: dict):
    """Draw the paper's Fig. 5 values above this reproduction's, on the same axes."""
    apply_style()
    fig, axes = plt.subplots(2, 2, figsize=(8.6, 6.0))
    paper = (_paper(data, "bar_seconds"), _paper(data, "circuits_per_second"))
    ours = (_ours(data, "epoch_seconds"), _ours(data, "circuits_per_second"))
    sources = ("Paper", "This reproduction, one laptop")
    for source, row, (runtime, rate) in zip(sources, axes, (paper, ours), strict=True):
        grouped_bars(row[0], LAYERS, runtime, LABELS)
        grouped_bars(row[1], LAYERS, rate, LABELS)
        row[0].set(
            title=f"{source}: (a) runtime",
            xlabel="number of layers",
            ylabel="runtime (s)",
        )
        row[1].set(
            title=f"{source}: (b) circuits per second",
            xlabel="number of layers",
            ylabel="circuits per second",
        )
    axes[0][0].legend(loc="upper left")
    fig.subplots_adjust(hspace=0.55, wspace=0.28, bottom=0.18, top=0.94)
    scope_note(
        fig,
        "Fig. 5 (5 qubits, one client) on the paper's axes; the two rows have different scales. "
        "Paper: runtime bars read from its Fig. 5a; circuits per second from its text "
        "(1 and 3 layers) and bars (2 layers). Ours: DQuLearn manager, bars = mean of 3 "
        f"repetitions. Scope: {data['scope']}.",
    )
    return fig


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--results", type=Path, default=Path(__file__).resolve().parents[1] / "results"
    )
    args = parser.parse_args()
    data = json.loads((args.results / "worker_scaling.json").read_text())
    for path in save(plot(data), "worker_scaling", args.results):
        print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
