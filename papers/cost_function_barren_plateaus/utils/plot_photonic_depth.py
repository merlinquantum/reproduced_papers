"""P3 (MerLin adaptation): photonic analogue of Fig. 6, local-cost training vs mesh depth.

Reads every run of a ``p3_photonic_depth_merlin`` sweep and writes to the
sweep directory and ``results/``:

- ``<name>.{png,csv}``: left, seed-averaged exact C_L vs iteration per depth d
  (Fig. 6 main panel); right, cumulative shots to reach 0.05 and 0.02 vs d
  (Fig. 6 inset). The csv has one row per (d, threshold): seeds crossing,
  median / min / max shots over crossing seeds (non-crossing seeds are
  counted, not imputed), the crossing of the seed-averaged curve (R12) and the
  number of trapped seeds;
- ``<name>_runs.csv``: one row per run (final cost, trap flag, crossings);
- ``<name>_checks.json``: the predeclared depth-trend verdicts of the LOG.md
  amendment "Phase 4 reopened: P3".

Usage (repo root)::

    python papers/cost_function_barren_plateaus/utils/plot_photonic_depth.py \\
        --sweep-dir papers/cost_function_barren_plateaus/outdir/sweeps/<p3_...>
"""

from __future__ import annotations

import argparse
import csv
import json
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
from scipy.stats import spearmanr

THRESHOLDS = (0.05, 0.02)
PRIMARY_THRESHOLD = 0.05
TRAP_MIN_COST = 0.05
TRAP_INTEGER_TOLERANCE = 0.02
MIN_CROSSING_SEEDS_PER_DEPTH = 2
MIN_QUALIFYING_DEPTHS = 3
SPEARMAN_ALPHA = 0.05
QUBIT_GROWTH_PER_LAYER = {"E4 reproduction": 1.45, "paper Fig. 6": 1.38}
THRESHOLD_MARKERS = {0.05: ("o", "tab:blue"), 0.02: ("s", "tab:orange")}


def is_trapped(final_local_cost: float, n_photons: int) -> bool:
    """One or more target modes empty: n * C_L close to a positive integer and C_L >= 0.05."""
    scaled = n_photons * final_local_cost
    return (
        final_local_cost >= TRAP_MIN_COST
        and round(scaled) >= 1
        and abs(scaled - round(scaled)) < TRAP_INTEGER_TOLERANCE
    )


def run_rows(sweep: dict) -> list[dict]:
    rows = []
    for run in sweep["runs"]:
        metrics = run["metrics"]
        if metrics["cost"] != "local":
            raise ValueError(f"P3 trains the local cost only, got {metrics['cost']}")
        row = {
            "depth": metrics["depth"],
            "n_photons": metrics["n_photons"],
            "n_parameters": metrics["n_parameters"],
            "seed": run["seed"],
            "run_dir": str(run["run_dir"]),
            "final_exact_local": metrics["final_exact_costs"]["local"],
            "final_exact_global": metrics["final_exact_costs"]["global"],
            "trapped": is_trapped(
                metrics["final_exact_costs"]["local"], metrics["n_photons"]
            ),
            "iterations": metrics["iterations"],
            "stop_reason": metrics["stop_reason"],
            "cumulative_shots": metrics["cumulative_shots"],
        }
        for threshold in THRESHOLDS:
            crossing = metrics["threshold_crossings"][
                f"exact_training_cost<={threshold:g}"
            ]
            row[f"shots_to_{threshold:g}"] = (
                crossing["cumulative_shots"] if crossing else None
            )
        rows.append(row)
    return sorted(rows, key=lambda r: (r["depth"], r["seed"]))


def depth_rows(sweep: dict, rows: list[dict]) -> tuple[list[dict], dict]:
    curves: dict[int, list[dict]] = {}
    for run in sweep["runs"]:
        curves.setdefault(run["metrics"]["depth"], []).append(
            read_iterations(run["run_dir"])
        )
    table = []
    for depth in sorted(curves):
        group = [r for r in rows if r["depth"] == depth]
        for threshold in THRESHOLDS:
            shots = [
                r[f"shots_to_{threshold:g}"]
                for r in group
                if r[f"shots_to_{threshold:g}"] is not None
            ]
            averaged = averaged_curve_crossing(
                curves[depth], "exact_training_cost", threshold
            )
            table.append(
                {
                    "depth": depth,
                    "threshold": threshold,
                    "seeds_completed": len(group),
                    "seeds_crossing": len(shots),
                    "seeds_trapped": sum(r["trapped"] for r in group),
                    "shots_median": float(np.median(shots)) if shots else math.nan,
                    "shots_min": min(shots) if shots else math.nan,
                    "shots_max": max(shots) if shots else math.nan,
                    "averaged_curve_shots": averaged["mean_cumulative_shots"]
                    if averaged
                    else math.nan,
                    "final_cost_median": float(
                        np.median([r["final_exact_local"] for r in group])
                    ),
                }
            )
    return table, curves


def depth_trend_verdict(rows: list[dict], table: list[dict], threshold: float) -> dict:
    """Predeclared rule: log-linear slope of median shots vs d, and Spearman over crossing seeds."""
    qualifying = [
        t
        for t in table
        if t["threshold"] == threshold
        and t["seeds_crossing"] >= MIN_CROSSING_SEEDS_PER_DEPTH
    ]
    result = {
        "threshold": threshold,
        "qualifying_depths": [t["depth"] for t in qualifying],
        "seeds_crossing_per_depth": {
            t["depth"]: t["seeds_crossing"]
            for t in table
            if t["threshold"] == threshold
        },
    }
    if len(qualifying) < MIN_QUALIFYING_DEPTHS:
        result["verdict"] = "inconclusive"
        return result
    fit = fit_log_linear(
        np.array([t["depth"] for t in qualifying], float),
        np.array([t["shots_median"] for t in qualifying]),
    )
    pairs = [
        (r["depth"], r[f"shots_to_{threshold:g}"])
        for r in rows
        if r[f"shots_to_{threshold:g}"] is not None
    ]
    rho, p_two_sided = spearmanr([d for d, _ in pairs], [s for _, s in pairs])
    p_one_sided = p_two_sided / 2 if rho > 0 else 1 - p_two_sided / 2
    reproduced = fit["slope"] > 0 and rho > 0 and p_one_sided < SPEARMAN_ALPHA
    result.update(
        log10_slope_per_column=fit["slope"],
        r_squared=fit["r_squared"],
        growth_factor_per_column=10 ** fit["slope"],
        growth_factor_per_two_columns=10 ** (2 * fit["slope"]),
        qubit_growth_per_layer=QUBIT_GROWTH_PER_LAYER,
        spearman_rho=float(rho),
        spearman_p_one_sided=float(p_one_sided),
        crossing_seeds_pooled=len(pairs),
        verdict="trend reproduced" if reproduced else "not detected",
    )
    return result


def plot(table: list[dict], curves: dict, n_photons: int, scope: str):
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
        label = f"d = {depth}" + (" (= m)" if depth == 2 * n_photons else "")
        left.semilogy(
            np.arange(1, length + 1),
            np.mean(padded, axis=0),
            color=colormap(index / max(1, len(depths) - 1)),
            lw=1,
            label=label,
        )
    for threshold in THRESHOLDS:
        left.axhline(threshold, color="gray", ls=":", lw=0.8)
    left.axhline(1 / n_photons, color="black", ls="--", lw=0.6, label="1/n (trap)")
    left.set_xlabel("iterations")
    left.set_ylabel("exact $C_L$ (mean over seeds)")
    left.legend(fontsize=6, ncol=2)
    for threshold in THRESHOLDS:
        marker, color = THRESHOLD_MARKERS[threshold]
        subset = [
            t for t in table if t["threshold"] == threshold and t["seeds_crossing"] > 0
        ]
        depth = np.array([t["depth"] for t in subset])
        median = np.array([t["shots_median"] for t in subset])
        low = median - np.array([t["shots_min"] for t in subset])
        high = np.array([t["shots_max"] for t in subset]) - median
        right.errorbar(
            depth,
            median,
            yerr=[low, high],
            fmt=marker + "-",
            color=color,
            capsize=2,
            label=f"$C_L$ = {threshold:g}: median over crossing seeds (min–max)",
        )
        for t in subset:
            right.annotate(
                f"{t['seeds_crossing']}/{t['seeds_completed']}",
                (t["depth"], t["shots_median"]),
                fontsize=6,
                xytext=(3, 3),
                textcoords="offset points",
                color=color,
            )
    right.set_yscale("log")
    right.set_xlabel(f"mesh depth d (columns; m = {2 * n_photons})")
    right.set_ylabel(
        "cumulative shots to reach threshold\n(label = crossing/total seeds)"
    )
    right.legend(fontsize=6)
    figure.suptitle(
        f"P3 (Fig. 6 analogue), n = {n_photons} photons, local cost, FOCK: {scope}",
        fontsize=9,
    )
    return figure


def _write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sweep-dir", required=True, type=Path)
    parser.add_argument("--name", default="p3_photonic_depth", help="Output file stem")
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
    photon_counts = {run["metrics"]["n_photons"] for run in sweep["runs"]}
    if len(photon_counts) != 1:
        raise ValueError(f"Sweep mixes photon numbers {photon_counts}")
    n_photons = photon_counts.pop()
    complete = (
        not sweep["not_completed"] and len(sweep["runs"]) == sweep["expected_runs"]
    )
    scope = (
        args.scope
        if complete
        else f"PARTIAL ({len(sweep['runs'])}/{sweep['expected_runs']} runs), {args.scope}"
    )
    rows = run_rows(sweep)
    table, curves = depth_rows(sweep, rows)
    checks = {
        "sweep_dir": str(args.sweep_dir),
        "runs_completed": len(sweep["runs"]),
        "runs_expected": sweep["expected_runs"],
        "not_completed": sweep["not_completed"],
        "n_photons": n_photons,
        "trapped_per_depth": {
            depth: sum(r["trapped"] for r in rows if r["depth"] == depth)
            for depth in sorted(curves)
        },
        "primary": depth_trend_verdict(rows, table, PRIMARY_THRESHOLD),
        "secondary": depth_trend_verdict(rows, table, 0.02),
    }
    destinations = [args.sweep_dir, RESULTS_DIR]
    write_figure_and_table(
        plot(table, curves, n_photons, scope), table, args.name, destinations
    )
    for directory in destinations:
        _write_csv(Path(directory) / f"{args.name}_runs.csv", rows)
        (Path(directory) / f"{args.name}_checks.json").write_text(
            json.dumps(checks, indent=2) + "\n", encoding="utf-8"
        )
    logging.info("CHECKS | %s", json.dumps(checks, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
