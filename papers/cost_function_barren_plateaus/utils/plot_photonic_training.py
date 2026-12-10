"""P2 (MerLin adaptation): global vs local photonic-cost training across photon numbers.

Reads every run of a ``p2_photonic_training_merlin`` sweep and writes to the
sweep directory and ``results/``:

- ``<name>_curves.{png,csv}``: exact training cost vs cumulative shots, one
  panel per photon number, every seed drawn (csv: one row per run);
- ``<name>_summary.{png,csv}``: per (n, cost) trained fraction (final exact
  cost <= ``--trained-threshold``) with Wilson 95% CI, final-cost spread, stop
  reasons, and the median cumulative shots to reach exact cost <= 0.1 over the
  runs that crossed (non-crossing runs are counted, not imputed);
- ``<name>_checks.json``: the predeclared P2 criteria of the Phase 4 adaptation
  plan (LOG.md): Fisher exact test of the trained fraction pooled over
  n >= ``--pooled-min-photons``, and the log10 slope per photon of the median
  shots to reach C <= 0.1.

Usage (repo root)::

    python papers/cost_function_barren_plateaus/utils/plot_photonic_training.py \\
        --sweep-dir papers/cost_function_barren_plateaus/outdir/sweeps/<p2_...>
"""

from __future__ import annotations

import argparse
import collections
import json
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
from cost_function_barren_plateaus.lib.statistics import fit_log_linear
from scipy.stats import fisher_exact

COLORS = {"global": GLOBAL_COLOR, "local": LOCAL_COLOR}
SHOTS_THRESHOLD_KEY = "exact_training_cost<=0.1"


def run_rows(sweep: dict) -> list[dict]:
    rows = []
    for run in sweep["runs"]:
        metrics = run["metrics"]
        cost = metrics["cost"]
        crossing = metrics["threshold_crossings"].get(SHOTS_THRESHOLD_KEY)
        final = metrics["final_exact_costs"]
        rows.append(
            {
                "n_photons": metrics["n_photons"],
                "n_modes": metrics["n_modes"],
                "n_parameters": metrics["n_parameters"],
                "cost": cost,
                "seed": run["seed"],
                "run_dir": str(run["run_dir"]),
                "initial_exact_training_cost": metrics["initial_exact_costs"][cost],
                "final_exact_training_cost": final[cost],
                "final_exact_global": final["global"],
                "final_exact_local": final["local"],
                # A local-cost run stuck at C_L = k/n has k target modes without a click.
                "final_local_times_n": final["local"] * metrics["n_photons"],
                "iterations": metrics["iterations"],
                "stop_reason": metrics["stop_reason"],
                "cumulative_shots": metrics["cumulative_shots"],
                "shots_to_cost_0.1": crossing["cumulative_shots"] if crossing else None,
                "training_seconds": metrics["training_seconds"],
            }
        )
    return sorted(rows, key=lambda r: (r["n_photons"], r["cost"], r["seed"]))


def summary_rows(rows: list[dict], expected_seeds: int, threshold: float) -> list[dict]:
    grouped = collections.defaultdict(list)
    for row in rows:
        grouped[(row["n_photons"], row["cost"])].append(row)
    summary = []
    for (n_photons, cost), group in sorted(grouped.items()):
        finals = [r["final_exact_training_cost"] for r in group]
        success = success_summary(finals, threshold)
        crossings = [
            r["shots_to_cost_0.1"] for r in group if r["shots_to_cost_0.1"] is not None
        ]
        stops = collections.Counter(r["stop_reason"] for r in group)
        summary.append(
            {
                "n_photons": n_photons,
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
                "runs_reaching_cost_0.1": len(crossings),
                "median_shots_to_cost_0.1": float(np.median(crossings))
                if crossings
                else math.nan,
                "iterations_median": float(np.median([r["iterations"] for r in group])),
                "cumulative_shots_median": float(
                    np.median([r["cumulative_shots"] for r in group])
                ),
                "training_seconds_total": float(
                    sum(r["training_seconds"] for r in group)
                ),
                "stop_reasons": ";".join(f"{k}={v}" for k, v in sorted(stops.items())),
            }
        )
    return summary


def predeclared_checks(
    rows: list[dict], summary: list[dict], pooled_min_photons: int, threshold: float
) -> dict:
    """Fisher test of trained fractions (n >= pooled_min_photons) and shots-to-0.1 slopes."""
    pooled = {}
    for cost in ("global", "local"):
        group = [
            r
            for r in rows
            if r["cost"] == cost and r["n_photons"] >= pooled_min_photons
        ]
        pooled[cost] = {
            "trained": sum(r["final_exact_training_cost"] <= threshold for r in group),
            "runs": len(group),
        }
    table = [
        [pooled[cost]["trained"], pooled[cost]["runs"] - pooled[cost]["trained"]]
        for cost in ("global", "local")
    ]
    _, p_two_sided = fisher_exact(table, alternative="two-sided")
    _, p_global_less = fisher_exact(table, alternative="less")
    slopes = {}
    for cost in ("global", "local"):
        points = [
            s for s in summary if s["cost"] == cost and s["runs_reaching_cost_0.1"] > 0
        ]
        fit = (
            fit_log_linear(
                np.array([s["n_photons"] for s in points], float),
                np.array([s["median_shots_to_cost_0.1"] for s in points]),
            )
            if len(points) >= 3
            else None
        )
        slopes[cost] = {
            "n_photons_used": [s["n_photons"] for s in points],
            "runs_used": [s["runs_reaching_cost_0.1"] for s in points],
            "log10_slope_per_photon": fit["slope"] if fit else None,
            "r_squared": fit["r_squared"] if fit else None,
        }
    fraction_lower = (
        pooled["global"]["trained"] / pooled["global"]["runs"]
        < pooled["local"]["trained"] / pooled["local"]["runs"]
    )
    shots_grow_faster = (
        slopes["global"]["log10_slope_per_photon"] is not None
        and slopes["local"]["log10_slope_per_photon"] is not None
        and slopes["global"]["log10_slope_per_photon"]
        > slopes["local"]["log10_slope_per_photon"]
    )
    return {
        "trained_threshold": threshold,
        "pooled_min_photons": pooled_min_photons,
        "pooled_trained": pooled,
        "fisher_table_rows_global_local_cols_trained_not": table,
        "fisher_p_two_sided": p_two_sided,
        "fisher_p_global_lower": p_global_less,
        "global_trained_fraction_lower": fraction_lower,
        "median_shots_to_cost_0.1_fits": slopes,
        "global_shots_grow_faster": shots_grow_faster,
        "contrast_preserved_by_plan_rule": bool(fraction_lower or shots_grow_faster),
    }


def plot_curves(sweep: dict, scope: str):
    photon_values = sorted({run["metrics"]["n_photons"] for run in sweep["runs"]})
    columns = 3
    rows_count = math.ceil(len(photon_values) / columns)
    figure, axes = plt.subplots(
        rows_count, columns, figsize=(3.4 * columns, 2.7 * rows_count), squeeze=False
    )
    for axis, n_photons in zip(axes.flat, photon_values):
        for run in sweep["runs"]:
            if run["metrics"]["n_photons"] != n_photons:
                continue
            curve = read_iterations(run["run_dir"])
            axis.loglog(
                curve["cumulative_shots"],
                np.maximum(curve["exact_training_cost"], 1e-16),
                color=COLORS[run["metrics"]["cost"]],
                lw=0.8,
                alpha=0.8,
            )
        axis.axhline(1 / n_photons, color="grey", lw=0.6, ls=":")
        axis.set_title(
            f"n = {n_photons} photons, m = {2 * n_photons} modes", fontsize=9
        )
        axis.set_ylim(1e-4, 2)
        axis.tick_params(labelsize=7)
    for axis in axes.flat[len(photon_values) :]:
        axis.axis("off")
    axes[-1][0].set_xlabel("cumulative shots")
    axes[0][0].set_ylabel("exact training cost")
    axes[0][0].plot([], [], color=GLOBAL_COLOR, label="$C_G$")
    axes[0][0].plot([], [], color=LOCAL_COLOR, label="$C_L$")
    axes[0][0].plot([], [], color="grey", ls=":", label="$1/n$")
    axes[0][0].legend(fontsize=7)
    figure.suptitle(
        f"P2 photonic training curves, d = 2 mesh, FOCK, threshold detection; {scope}",
        fontsize=9,
    )
    return figure


def plot_summary(summary: list[dict], threshold: float, scope: str):
    figure, (left, right) = plt.subplots(1, 2, figsize=(9, 3.6))
    for offset, cost in ((-0.08, "global"), (0.08, "local")):
        subset = [s for s in summary if s["cost"] == cost]
        n = np.array([s["n_photons"] for s in subset], float) + offset
        fraction = np.array([s["trained_fraction"] for s in subset])
        low = fraction - np.array([s["trained_ci_low"] for s in subset])
        high = np.array([s["trained_ci_high"] for s in subset]) - fraction
        left.errorbar(
            n,
            fraction,
            yerr=[low, high],
            fmt="o-",
            color=COLORS[cost],
            label=f"$C_{{{cost[0].upper()}}}$",
            capsize=2,
        )
        crossed = [s for s in subset if s["runs_reaching_cost_0.1"] > 0]
        right.semilogy(
            [s["n_photons"] + offset for s in crossed],
            [s["median_shots_to_cost_0.1"] for s in crossed],
            "o-",
            color=COLORS[cost],
            label=f"$C_{{{cost[0].upper()}}}$",
        )
        for s in crossed:
            right.annotate(
                f"{s['runs_reaching_cost_0.1']}/{s['runs_completed']}",
                (s["n_photons"] + offset, s["median_shots_to_cost_0.1"]),
                fontsize=6,
                xytext=(3, 3),
                textcoords="offset points",
                color=COLORS[cost],
            )
    left.set_xlabel("number of photons n")
    left.set_ylabel(f"fraction with final cost ≤ {threshold}\n(Wilson 95% CI)")
    left.set_ylim(-0.05, 1.05)
    left.legend(fontsize=8)
    right.set_xlabel("number of photons n")
    right.set_ylabel(
        "median cumulative shots to cost ≤ 0.1\n(runs that crossed; label = crossed/runs)"
    )
    right.legend(fontsize=8)
    figure.suptitle(
        f"P2 photonic training summary, d = 2 mesh, FOCK; {scope}", fontsize=9
    )
    return figure


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sweep-dir", required=True, type=Path)
    parser.add_argument(
        "--name", default="p2_photonic_training", help="Output file stem"
    )
    parser.add_argument("--trained-threshold", type=float, default=1e-2)
    parser.add_argument("--pooled-min-photons", type=int, default=6)
    parser.add_argument(
        "--scope", default="MerLin adaptation, reduced-scope validation"
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    sweep = load_sweep(args.sweep_dir)
    if any(
        run["metrics"]["experiment"] != "photonic_training" for run in sweep["runs"]
    ):
        raise ValueError("All runs must be photonic_training runs")
    complete = (
        not sweep["not_completed"] and len(sweep["runs"]) == sweep["expected_runs"]
    )
    scope = (
        args.scope
        if complete
        else f"PARTIAL ({len(sweep['runs'])}/{sweep['expected_runs']} runs), {args.scope}"
    )
    rows = run_rows(sweep)
    summary = summary_rows(rows, len(sweep["spec"]["seeds"]), args.trained_threshold)
    checks = predeclared_checks(
        rows, summary, args.pooled_min_photons, args.trained_threshold
    )
    checks.update(
        sweep_dir=str(args.sweep_dir),
        runs_completed=len(sweep["runs"]),
        runs_expected=sweep["expected_runs"],
        not_completed=sweep["not_completed"],
    )
    destinations = [args.sweep_dir, RESULTS_DIR]
    write_figure_and_table(
        plot_curves(sweep, scope), rows, f"{args.name}_curves", destinations
    )
    write_figure_and_table(
        plot_summary(summary, args.trained_threshold, scope),
        summary,
        f"{args.name}_summary",
        destinations,
    )
    for directory in destinations:
        (Path(directory) / f"{args.name}_checks.json").write_text(
            json.dumps(checks, indent=2) + "\n", encoding="utf-8"
        )
    logging.info("CHECKS | %s", json.dumps(checks, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
