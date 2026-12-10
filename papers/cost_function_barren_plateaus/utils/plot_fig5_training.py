"""E3 / Fig. 5: global vs local autoencoder training across n_B from a sweep directory.

Reads every run of an ``e3_fig5_*`` sweep (``sweep_status.json``,
``run_status.json``, ``metrics.json``, ``iterations.csv``) and writes to the
sweep directory and ``results/``:

- ``e3_fig5_curves.{png,csv}``: exact training cost vs iteration, one panel per
  n_B, every seed drawn (csv: one row per run with its final values);
- ``e3_fig5_summary.{png,csv}``: per (n_B, cost) success fraction (predeclared
  rule: final exact training cost <= ``--trained-threshold``) with Wilson 95%
  CI, median / min / max final cost, iterations and stop reasons.

Coverage against the planned matrix is checked; a sweep with missing or
failed runs is labelled PARTIAL in the figures and tables.

Usage (repo root)::

    python papers/cost_function_barren_plateaus/utils/plot_fig5_training.py \\
        --sweep-dir papers/cost_function_barren_plateaus/outdir/sweeps/<e3_fig5_...>
"""

from __future__ import annotations

import argparse
import collections
import logging
import math
from pathlib import Path

import _paths  # noqa: F401
import matplotlib.pyplot as plt
import numpy as np
from cost_function_barren_plateaus.lib.aggregate import (
    load_sweep,
    read_iterations,
    success_summary,
)
from cost_function_barren_plateaus.lib.figure_output import (
    RESULTS_DIR,
    write_figure_and_table,
)
from cost_function_barren_plateaus.lib.plotting import GLOBAL_COLOR, LOCAL_COLOR

COLORS = {"global": GLOBAL_COLOR, "local": LOCAL_COLOR}


def run_rows(sweep: dict) -> list[dict]:
    rows = []
    for run in sweep["runs"]:
        metrics = run["metrics"]
        cost = metrics["cost"]
        rows.append(
            {
                "n_b": metrics["n_b"],
                "cost": cost,
                "seed": run["seed"],
                "run_dir": str(run["run_dir"]),
                "initial_exact_global": metrics["initial_exact_costs"]["global"],
                "initial_exact_local": metrics["initial_exact_costs"]["local"],
                "final_exact_training_cost": metrics["final_exact_costs"][cost],
                "final_exact_global": metrics["final_exact_costs"]["global"],
                "final_exact_local": metrics["final_exact_costs"]["local"],
                "iterations": metrics["iterations"],
                "stop_reason": metrics["stop_reason"],
                "cumulative_shots": metrics["cumulative_shots"],
                "final_shots_per_evaluation": metrics["final_shots_per_evaluation"],
            }
        )
    return sorted(rows, key=lambda r: (r["n_b"], r["cost"], r["seed"]))


def summary_rows(rows: list[dict], expected_seeds: int, threshold: float) -> list[dict]:
    grouped = collections.defaultdict(list)
    for row in rows:
        grouped[(row["n_b"], row["cost"])].append(row)
    summary = []
    for (n_b, cost), group in sorted(grouped.items()):
        finals = [r["final_exact_training_cost"] for r in group]
        success = success_summary(finals, threshold)
        stops = collections.Counter(r["stop_reason"] for r in group)
        summary.append(
            {
                "n_b": n_b,
                "cost": cost,
                "runs_completed": len(group),
                "runs_expected": expected_seeds,
                "trained": success["successes"],
                "trained_fraction": success["fraction"],
                "trained_ci_low": success["ci_low"],
                "trained_ci_high": success["ci_high"],
                "final_cost_median": float(np.median(finals)),
                "final_cost_min": min(finals),
                "final_cost_max": max(finals),
                "final_cost_mean": float(np.mean(finals)),
                "final_cost_std": float(np.std(finals, ddof=1))
                if len(finals) > 1
                else math.nan,
                "initial_cost_mean": float(
                    np.mean([r[f"initial_exact_{cost}"] for r in group])
                ),
                "iterations_median": float(np.median([r["iterations"] for r in group])),
                "cumulative_shots_median": float(
                    np.median([r["cumulative_shots"] for r in group])
                ),
                "stop_reasons": ";".join(f"{k}={v}" for k, v in sorted(stops.items())),
            }
        )
    return summary


def plot_curves(sweep: dict, scope: str):
    n_b_values = sorted({run["metrics"]["n_b"] for run in sweep["runs"]})
    columns = 4
    rows_count = math.ceil(len(n_b_values) / columns)
    figure, axes = plt.subplots(
        rows_count, columns, figsize=(3.2 * columns, 2.5 * rows_count), squeeze=False
    )
    for axis, n_b in zip(axes.flat, n_b_values):
        for run in sweep["runs"]:
            if run["metrics"]["n_b"] != n_b:
                continue
            curve = read_iterations(run["run_dir"])
            cost = run["metrics"]["cost"]
            axis.semilogy(
                curve["iteration"],
                np.maximum(curve["exact_training_cost"], 1e-16),
                color=COLORS[cost],
                lw=0.8,
                alpha=0.8,
            )
        axis.set_title(f"$n_B$ = {n_b}", fontsize=9)
        axis.set_ylim(1e-4, 2)
        axis.tick_params(labelsize=7)
    for axis in axes.flat[len(n_b_values) :]:
        axis.axis("off")
    axes[-1][0].set_xlabel("iterations")
    axes[0][0].set_ylabel("exact training cost")
    axes[0][0].plot([], [], color=GLOBAL_COLOR, label="$C_G'$")
    axes[0][0].plot([], [], color=LOCAL_COLOR, label="$C_L'$")
    axes[0][0].legend(fontsize=7)
    figure.suptitle(f"E3 (Fig. 5) autoencoder training, L = 2: {scope}", fontsize=9)
    return figure


def plot_summary(summary: list[dict], scope: str, threshold: float):
    figure, (left, right) = plt.subplots(1, 2, figsize=(10, 3.8))
    for cost in ("global", "local"):
        subset = [r for r in summary if r["cost"] == cost]
        n_b = np.array([r["n_b"] for r in subset])
        median = np.array([r["final_cost_median"] for r in subset])
        low = median - np.array([r["final_cost_min"] for r in subset])
        high = np.array([r["final_cost_max"] for r in subset]) - median
        left.errorbar(
            n_b,
            median,
            yerr=[low, high],
            fmt="o-",
            color=COLORS[cost],
            capsize=2,
            label=f"$C_{{{cost[0].upper()}}}'$ median (min–max)",
        )
        fraction = np.array([r["trained_fraction"] for r in subset])
        ci = np.array(
            [
                fraction - [r["trained_ci_low"] for r in subset],
                [r["trained_ci_high"] for r in subset] - fraction,
            ]
        )
        right.errorbar(
            n_b,
            fraction,
            yerr=ci,
            fmt="o-",
            color=COLORS[cost],
            capsize=2,
            label=f"$C_{{{cost[0].upper()}}}'$",
        )
    left.axhline(threshold, color="gray", ls=":", lw=1)
    left.set_yscale("log")
    left.set_xlabel("$n_B$")
    left.set_ylabel("final exact training cost")
    left.legend(fontsize=7)
    right.set_ylim(-0.05, 1.05)
    right.set_xlabel("$n_B$")
    right.set_ylabel(f"fraction with final cost ≤ {threshold:g}\n(Wilson 95% CI)")
    right.legend(fontsize=7)
    figure.suptitle(f"E3 (Fig. 5) summary: {scope}", fontsize=9)
    return figure


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sweep-dir", required=True, type=Path)
    parser.add_argument("--trained-threshold", type=float, default=1e-2)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    sweep = load_sweep(args.sweep_dir)
    expected_seeds = len(sweep["spec"]["seeds"])
    complete = (
        not sweep["not_completed"] and len(sweep["runs"]) == sweep["expected_runs"]
    )
    coverage = (
        f"COMPLETE SWEEP {len(sweep['runs'])}/{sweep['expected_runs']} runs"
        if complete
        else f"PARTIAL SWEEP {len(sweep['runs'])}/{sweep['expected_runs']} runs"
    )
    scope = (
        f"paper-accurate settings, {expected_seeds} seeds per point; optimizer "
        f"details are predeclared substitutes (LOG.md); {coverage}"
    )
    logging.info("COVERAGE | %s | not_completed=%s", coverage, sweep["not_completed"])
    rows = run_rows(sweep)
    summary = summary_rows(rows, expected_seeds, args.trained_threshold)
    destinations = [args.sweep_dir, RESULTS_DIR]
    write_figure_and_table(
        plot_curves(sweep, scope), rows, "e3_fig5_curves", destinations
    )
    write_figure_and_table(
        plot_summary(summary, scope, args.trained_threshold),
        summary,
        "e3_fig5_summary",
        destinations,
    )
    for row in summary:
        logging.info("SUMMARY | %s", row)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
