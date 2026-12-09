"""Plot the multi-tenant result on the axes of the paper's Fig. 6.

Usage (from the repository root)::

    python papers/DQuLearn/utils/plot_multi_tenant.py

Reads ``results/multi_tenant.json`` (built by ``build_results.py``). Top row:
the paper's Fig. 6 values (bars measured on the rendered page). Bottom row:
this reproduction, four jobs submitted together to workers of 5, 10, 15 and 20
qubits, single-tenant (one circuit per worker) and multi-tenant (DQuLearn's
lowest-CPU rule); mean of 3 seeds as bars. (a) runtime of each
job, here its completion time from the common start, (b) its circuits per
second. Saves ``results/multi_tenant.png``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from plot_style import apply_style, grouped_bars, save, scope_note

JOBS = ("5Q/1L", "5Q/2L", "7Q/1L", "7Q/2L")
MODES = ("single_least_cpu", "multi_least_cpu")
LABELS = ("single-tenant", "multi-tenant")


def _ours(cells: dict) -> list:
    return [[cells[mode][job]["mean"] for job in JOBS] for mode in MODES]


def _paper(data: dict, key: str) -> list:
    return [[data["paper"][job][key][i] for job in JOBS] for i in range(len(MODES))]


def plot(data: dict):
    """Draw the paper's Fig. 6 values above this reproduction's, on the same axes."""
    apply_style()
    fig, axes = plt.subplots(2, 2, figsize=(8.6, 6.0))
    paper = (_paper(data, "bars"), _paper(data, "cps_bars"))
    ours = (_ours(data["modes"]), _ours(data["circuits_per_second"]))
    sources = ("Paper", "This reproduction, one laptop")
    for source, row, (runtime, rate) in zip(sources, axes, (paper, ours), strict=True):
        grouped_bars(row[0], JOBS, runtime, LABELS)
        grouped_bars(row[1], JOBS, rate, LABELS)
        row[0].set(
            title=f"{source}: (a) runtime",
            xlabel="number of qubits and layers",
            ylabel="runtime (s)",
        )
        row[1].set(
            title=f"{source}: (b) circuits per second",
            xlabel="number of qubits and layers",
            ylabel="circuits per second",
        )
    axes[0][0].legend(loc="upper left")
    fig.subplots_adjust(hspace=0.55, wspace=0.28, bottom=0.18, top=0.94)
    scope_note(
        fig,
        "Fig. 6 (four concurrent jobs on workers of 5, 10, 15, 20 qubits) on the paper's axes; "
        "the two rows have different scales. Paper: bars read from its Fig. 6. Ours: runtime = "
        "each job's completion time from the common start; 7-qubit jobs of 2,016 × layers "
        "circuits (Sec. IV-C1), about 1,440 × layers in Fig. 6; bars = mean of 3 seeds "
        f"(the seed shuffles the submission order). Scope: {data['scope']}.",
    )
    return fig


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--results", type=Path, default=Path(__file__).resolve().parents[1] / "results"
    )
    args = parser.parse_args()
    data = json.loads((args.results / "multi_tenant.json").read_text())
    for path in save(plot(data), "multi_tenant", args.results):
        print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
