"""E2 / Prop. 1: narrow-gorge probabilities across seeds against the bounds.

Reads completed ``narrow_gorge`` runs (one per seed) and writes
``e2_narrow_gorge.{png,csv}`` to the first run directory and ``results/``.

Usage (repo root)::

    python papers/cost_function_barren_plateaus/utils/plot_prop1_narrow_gorge.py \\
        --run-dirs <run_seed2> <run_seed11> <run_seed12>
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import _paths  # noqa: F401
import matplotlib.pyplot as plt
from cost_function_barren_plateaus.lib.aggregate import (
    load_completed_run,
    seed_statistics,
)
from cost_function_barren_plateaus.lib.figure_output import (
    RESULTS_DIR,
    write_figure_and_table,
)


def build_table(runs: list[dict]) -> list[dict]:
    """Mean ± sd of Pr{C <= delta} over seeds per (cost, delta, n), with the bound."""
    keyed = {}
    for run in runs:
        for row in run["metrics"]["rows"]:
            key = (row["cost"], row["delta"], row["n_qubits"])
            keyed.setdefault(key, []).append(row)
    rows = []
    for (cost, delta, n_qubits), group in sorted(keyed.items()):
        if len(group) != len(runs):
            raise ValueError(f"Point {cost, delta, n_qubits} missing in some seed")
        stats = seed_statistics([row["probability"] for row in group])
        rows.append(
            {
                "cost": cost,
                "delta": delta,
                "n_qubits": n_qubits,
                "seeds": stats["n"],
                "samples_per_seed": group[0]["samples"],
                "probability_mean": stats["mean"],
                "probability_std": stats["std"],
                "bound": group[0]["bound"],
                "bound_kind": group[0]["bound_kind"],
                "seeds_consistent_with_bound": sum(
                    bool(row["consistent_with_bound"]) for row in group
                ),
            }
        )
    return rows


def plot(rows: list[dict], n_seeds: int):
    figure, axes = plt.subplots(1, 2, figsize=(9.5, 3.8))
    for axis, cost in zip(axes, ("global", "local")):
        subset = [row for row in rows if row["cost"] == cost]
        for delta in sorted({row["delta"] for row in subset}):
            points = [row for row in subset if row["delta"] == delta]
            n = [row["n_qubits"] for row in points]
            floor = 0.5 / (points[0]["samples_per_seed"] * n_seeds)
            line = axis.errorbar(
                n,
                [max(row["probability_mean"], floor) for row in points],
                yerr=[row["probability_std"] for row in points],
                fmt="o-",
                ms=3,
                label=f"δ = {delta}",
            )
            axis.plot(
                n, [row["bound"] for row in points], "--", color=line[0].get_color()
            )
        kind = "upper" if cost == "global" else "lower"
        axis.set_yscale("log" if cost == "global" else "linear")
        axis.set_xlabel("number of qubits n")
        axis.set_ylabel(r"Pr$\{C \leq \delta\}$ (mean ± sd)")
        axis.set_title(
            f"$C_{{{cost[0].upper()}}}$; dashed: Prop. 1 {kind} bound", fontsize=9
        )
        axis.legend(fontsize=7)
    figure.suptitle(
        f"E2 narrow gorge (Prop. 1), paper-accurate, {n_seeds} seeds; "
        "zero counts drawn at 0.5/(total samples)",
        fontsize=9,
    )
    return figure


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run-dirs", nargs="+", required=True, type=Path)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    runs = [load_completed_run(path) for path in args.run_dirs]
    if any(run["metrics"]["experiment"] != "narrow_gorge" for run in runs):
        raise ValueError("All runs must be narrow_gorge runs")
    rows = build_table(runs)
    write_figure_and_table(
        plot(rows, len(runs)), rows, "e2_narrow_gorge", [args.run_dirs[0], RESULTS_DIR]
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
