"""E4 / Fig. 6: local-cost training vs depth L and shots to reach fixed cost values.

Reads every run of an ``e4_fig6_*`` sweep and writes to the sweep directory
and ``results/``:

- ``e4_fig6_depth.{png,csv}``: left, seed-averaged exact C_L' vs iteration per
  L (Fig. 6 main panel); right, cumulative shots to reach each threshold vs L
  (Fig. 6 inset). The csv has one row per (L, threshold) with the per-seed
  statistics (seeds that cross only; non-crossing seeds are counted, not
  imputed) and the crossing of the seed-averaged curve (R12 in LOG.md);
- ``e4_fig6_depth_fits.csv``: log-linear fit of median shots vs L.

Paper values for the inset are read from the figure at the two ends only
(L = 2 and L = 20) and drawn as hollow markers.

Usage (repo root)::

    python papers/cost_function_barren_plateaus/utils/plot_fig6_depth.py \\
        --sweep-dir papers/cost_function_barren_plateaus/outdir/sweeps/<e4_fig6_...>
"""

from __future__ import annotations

import argparse
import csv
import logging
import math
from pathlib import Path

import _paths  # noqa: F401
import matplotlib.pyplot as plt
import numpy as np
from cost_function_barren_plateaus.lib.aggregate import (
    averaged_curve_crossing,
    load_sweep,
    read_iterations,
)
from cost_function_barren_plateaus.lib.figure_output import (
    RESULTS_DIR,
    write_figure_and_table,
)
from cost_function_barren_plateaus.lib.statistics import fit_log_linear

THRESHOLDS = (0.05, 0.02)
# Fig. 6 inset, read by eye from the published figure (approximate, ends only).
PAPER_INSET_ENDPOINTS = {0.05: {2: 2e6, 20: 7e8}, 0.02: {2: 7e6, 20: 3e9}}
THRESHOLD_MARKERS = {0.05: ("o", "tab:blue"), 0.02: ("s", "tab:orange")}


def build_table(sweep: dict) -> tuple[list[dict], dict]:
    by_depth: dict[int, list[dict]] = {}
    for run in sweep["runs"]:
        by_depth.setdefault(run["metrics"]["layers"], []).append(run)
    curves = {
        depth: [read_iterations(run["run_dir"]) for run in runs]
        for depth, runs in by_depth.items()
    }
    rows = []
    for depth in sorted(by_depth):
        runs = by_depth[depth]
        for threshold in THRESHOLDS:
            key = f"exact_training_cost<={threshold:g}"
            crossings = [run["metrics"]["threshold_crossings"][key] for run in runs]
            shots = [c["cumulative_shots"] for c in crossings if c is not None]
            averaged = averaged_curve_crossing(
                curves[depth], "exact_training_cost", threshold
            )
            rows.append(
                {
                    "layers": depth,
                    "threshold": threshold,
                    "seeds_completed": len(runs),
                    "seeds_crossing": len(shots),
                    "shots_median": float(np.median(shots)) if shots else math.nan,
                    "shots_mean": float(np.mean(shots)) if shots else math.nan,
                    "shots_std": float(np.std(shots, ddof=1))
                    if len(shots) > 1
                    else math.nan,
                    "shots_min": min(shots) if shots else math.nan,
                    "shots_max": max(shots) if shots else math.nan,
                    "averaged_curve_iteration": averaged["iteration"]
                    if averaged
                    else None,
                    "averaged_curve_shots": averaged["mean_cumulative_shots"]
                    if averaged
                    else math.nan,
                    "paper_shots_read_from_figure": PAPER_INSET_ENDPOINTS[
                        threshold
                    ].get(depth),
                }
            )
    return rows, curves


def build_fits(rows: list[dict]) -> list[dict]:
    fits = []
    for threshold in THRESHOLDS:
        for column in ("shots_median", "averaged_curve_shots"):
            subset = [
                r
                for r in rows
                if r["threshold"] == threshold and math.isfinite(r[column])
            ]
            if len(subset) < 3:
                continue
            depth = np.array([r["layers"] for r in subset], float)
            fit = fit_log_linear(depth, np.array([r[column] for r in subset]))
            fits.append(
                {
                    "threshold": threshold,
                    "quantity": column,
                    "points": len(subset),
                    "log10_slope_per_layer": fit["slope"],
                    "growth_factor_per_layer": 10 ** fit["slope"],
                    "r_squared": fit["r_squared"],
                }
            )
    return fits


def plot(rows: list[dict], curves: dict, scope: str):
    figure, (left, right) = plt.subplots(1, 2, figsize=(10.5, 4.0))
    colormap = plt.get_cmap("viridis")
    depths = sorted(curves)
    for index, depth in enumerate(depths):
        length = max(len(c["iteration"]) for c in curves[depth])
        padded = [
            np.concatenate(
                [
                    c["exact_training_cost"],
                    np.full(length - len(c["iteration"]), c["exact_training_cost"][-1]),
                ]
            )
            for c in curves[depth]
        ]
        left.semilogy(
            np.arange(1, length + 1),
            np.mean(padded, axis=0),
            color=colormap(index / max(1, len(depths) - 1)),
            lw=1,
            label=f"L = {depth}",
        )
    for threshold in THRESHOLDS:
        left.axhline(threshold, color="gray", ls=":", lw=0.8)
    left.set_xlabel("iterations")
    left.set_ylabel("exact $C_L'$ (mean over seeds)")
    left.legend(fontsize=6, ncol=2)
    for threshold in THRESHOLDS:
        marker, color = THRESHOLD_MARKERS[threshold]
        subset = [r for r in rows if r["threshold"] == threshold]
        depth = np.array([r["layers"] for r in subset])
        median = np.array([r["shots_median"] for r in subset])
        low = median - np.array([r["shots_min"] for r in subset])
        high = np.array([r["shots_max"] for r in subset]) - median
        right.errorbar(
            depth,
            median,
            yerr=[low, high],
            fmt=marker + "-",
            color=color,
            capsize=2,
            label=f"$C_L'$ = {threshold:g}: median over crossing seeds (min–max)",
        )
        right.plot(
            depth,
            [r["averaged_curve_shots"] for r in subset],
            marker,
            color=color,
            ms=8,
            markerfacecolor="none",
            markeredgewidth=0.6,
            alpha=0.6,
            label=f"{threshold:g}: seed-averaged curve",
        )
        paper = PAPER_INSET_ENDPOINTS[threshold]
        right.plot(
            list(paper),
            list(paper.values()),
            "*",
            color=color,
            ms=11,
            markerfacecolor="none",
            label=f"{threshold:g}: paper (read from figure)",
        )
    right.set_yscale("log")
    right.set_xlabel("number of layers L")
    right.set_ylabel("cumulative shots to reach threshold")
    right.legend(fontsize=6)
    figure.suptitle(f"E4 (Fig. 6) depth scaling, $n_B$ = 10: {scope}", fontsize=9)
    return figure


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sweep-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    sweep = load_sweep(args.sweep_dir)
    complete = (
        not sweep["not_completed"] and len(sweep["runs"]) == sweep["expected_runs"]
    )
    coverage = (
        f"{'COMPLETE' if complete else 'PARTIAL'} SWEEP "
        f"{len(sweep['runs'])}/{sweep['expected_runs']} runs"
    )
    scope = (
        f"paper-accurate settings, {len(sweep['spec']['seeds'])} seeds per L; "
        f"optimizer details are predeclared substitutes; {coverage}"
    )
    logging.info("COVERAGE | %s | not_completed=%s", coverage, sweep["not_completed"])
    rows, curves = build_table(sweep)
    fits = build_fits(rows)
    destinations = [args.sweep_dir, RESULTS_DIR]
    write_figure_and_table(
        plot(rows, curves, scope), rows, "e4_fig6_depth", destinations
    )
    for directory in destinations if fits else []:
        with (Path(directory) / "e4_fig6_depth_fits.csv").open(
            "w", newline="", encoding="utf-8"
        ) as handle:
            writer = csv.DictWriter(handle, fieldnames=list(fits[0]))
            writer.writeheader()
            writer.writerows(fits)
    for row in rows:
        logging.info("ROW | %s", row)
    for fit in fits:
        logging.info("FIT | %s", fit)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
