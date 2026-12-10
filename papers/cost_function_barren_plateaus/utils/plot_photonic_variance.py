"""P1 (MerLin adaptation): photonic gradient variances across seeds, fits and predeclared checks.

Reads completed ``photonic_variance`` runs that share one configuration except
the seed (one computation space), and writes to the first run directory and
``results/``:

- ``<name>.{png,csv}``: seed mean ± sd of Var dC vs photon number, one panel per
  mesh depth rule, for each recorded parameter;
- ``<name>_fits.csv``: exponential and power-law fits of the seed-mean variance
  per (depth rule, cost, parameter), over reliable points only;
- ``<name>_checks.json``: the predeclared P1 criteria of the Phase 4 adaptation
  plan (LOG.md), the depth-1 closed-form comparison (amendment 13:05), the
  zero-mean z-score counts and the faithfulness violation total.

Reliability: a seed-mean point is excluded from the fits when its relative
standard error, ``sqrt(sum_i (rse_i * var_i)^2) / (k * mean)`` over the k seeds
from the per-run bootstrap standard errors, exceeds 0.5 (plan threshold).

Usage (repo root)::

    python papers/cost_function_barren_plateaus/utils/plot_photonic_variance.py \\
        --name p1_photonic_variance_fock --run-dirs <seed21> <seed22> <seed23>
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import textwrap
from pathlib import Path

import _paths  # noqa: F401
import matplotlib.pyplot as plt
import numpy as np
from cost_function_barren_plateaus.lib.aggregate import (
    load_completed_run,
    seed_statistics,
)
from cost_function_barren_plateaus.lib.figure_output import (
    RESULTS_DIR,
    write_figure_and_table,
)
from cost_function_barren_plateaus.lib.plotting import GLOBAL_COLOR, LOCAL_COLOR
from cost_function_barren_plateaus.lib.statistics import fit_log_linear, fit_log_log

PARAMETERS = (
    "first_edge_theta",
    "first_centre_theta",
    "last_centre_theta",
    "mean_theta",
)
PARAMETERS_WITH_POINT_STATISTICS = PARAMETERS[:3]
SHALLOW_DEPTH_RULES = ("1", "2", "4")
UNRELIABLE_RELATIVE_STANDARD_ERROR = 0.5
EXPONENTIAL_MIN_R_SQUARED = 0.95
LOCAL_TO_GLOBAL_MAX_SLOPE_RATIO = 1 / 3
CLOSED_FORM_MIN_COVERAGE = 0.9


def depth_one_closed_form(cost: str, n_photons: int) -> float:
    """Var dC/dtheta at depth 1, where the mesh is the paper's warm-up product ansatz.

    C_G = 1 - prod_k cos^2(theta_k/2) gives (1/8)(3/8)^(n-1); C_L = 1 - mean_k
    cos^2(theta_k/2) gives 1/(8 n^2), for theta ~ U[0, 2 pi).
    """
    if cost == "global":
        return 0.125 * 0.375 ** (n_photons - 1)
    return 1.0 / (8.0 * n_photons**2)


def build_table(runs: list[dict]) -> list[dict]:
    """One row per (depth rule, n, cost, parameter) with seed statistics and reliability."""
    keyed: dict[tuple, list[dict]] = {}
    for run in runs:
        for row in run["metrics"]["rows"]:
            keyed.setdefault((row["depth_rule"], row["n_photons"]), []).append(row)
    rows = []
    for (depth_rule, n_photons), group in sorted(
        keyed.items(),
        key=lambda item: (
            item[0][0] == "m",
            int(item[0][0]) if item[0][0] != "m" else 0,
            item[0][1],
        ),
    ):
        if len(group) != len(runs):
            raise ValueError(
                f"Point depth={depth_rule}, n={n_photons} missing in some seed"
            )
        for cost in ("global", "local"):
            for parameter in PARAMETERS:
                key = f"{cost}_{parameter}"
                variances = [row[f"{key}_variance"] for row in group]
                stats = seed_statistics(variances)
                combined_se = math.sqrt(
                    sum(
                        (row[f"{key}_relative_se"] * row[f"{key}_variance"]) ** 2
                        for row in group
                    )
                ) / len(group)
                relative_se = (
                    combined_se / stats["mean"] if stats["mean"] > 0 else math.inf
                )
                rows.append(
                    {
                        "depth_rule": depth_rule,
                        "depth": group[0]["depth"],
                        "n_photons": n_photons,
                        "n_modes": group[0]["n_modes"],
                        "cost": cost,
                        "parameter": parameter,
                        "seeds": stats["n"],
                        "samples_per_seed": group[0]["samples"],
                        "variance_mean": stats["mean"],
                        "variance_std": stats["std"],
                        "seed_mean_relative_se": relative_se,
                        "reliable": relative_se <= UNRELIABLE_RELATIVE_STANDARD_ERROR,
                        "mean_cost": float(
                            np.mean([row[f"mean_{cost}_cost"] for row in group])
                        ),
                        "mean_collision_free_probability": float(
                            np.mean(
                                [
                                    row["mean_collision_free_probability"]
                                    for row in group
                                ]
                            )
                        ),
                    }
                )
    return rows


def build_fits(rows: list[dict]) -> list[dict]:
    """Fits of the reliable seed-mean variances per (depth rule, cost, parameter)."""
    fits = []
    for depth_rule in dict.fromkeys(row["depth_rule"] for row in rows):
        for cost in ("global", "local"):
            for parameter in PARAMETERS:
                subset = [
                    row
                    for row in rows
                    if (row["depth_rule"], row["cost"], row["parameter"])
                    == (depth_rule, cost, parameter)
                ]
                reliable = [row for row in subset if row["reliable"]]
                fit = {
                    "depth_rule": depth_rule,
                    "cost": cost,
                    "parameter": parameter,
                    "points_total": len(subset),
                    "points_reliable": len(reliable),
                    "n_reliable": " ".join(str(row["n_photons"]) for row in reliable),
                }
                if len(reliable) >= 3:
                    n = np.array([row["n_photons"] for row in reliable], float)
                    variance = np.array([row["variance_mean"] for row in reliable])
                    exponential, power = (
                        fit_log_linear(n, variance),
                        fit_log_log(n, variance),
                    )
                    fit.update(
                        log10_slope_per_photon=exponential["slope"],
                        exponential_r_squared=exponential["r_squared"],
                        power_law_exponent=power["exponent"],
                        power_law_r_squared=power["r_squared"],
                        exponential_decay_detected=exponential["r_squared"]
                        >= EXPONENTIAL_MIN_R_SQUARED
                        and exponential["r_squared"] > power["r_squared"],
                        polynomial=power["r_squared"] > exponential["r_squared"],
                    )
                fits.append(fit)
    return fits


def shallow_contrast_checks(fits: list[dict]) -> dict:
    """Predeclared P1 criterion, evaluated for every recorded parameter.

    Preserved at depth d when the global fit detects exponential decay and the
    local fit is polynomial, or its log10 slope is at most 1/3 of the global one.
    The plan names no single parameter, so the verdict requires all parameters.
    """
    by_key = {(fit["depth_rule"], fit["cost"], fit["parameter"]): fit for fit in fits}
    details = []
    for depth_rule in SHALLOW_DEPTH_RULES:
        for parameter in PARAMETERS:
            global_fit = by_key[(depth_rule, "global", parameter)]
            local_fit = by_key[(depth_rule, "local", parameter)]
            if (
                "log10_slope_per_photon" not in global_fit
                or "log10_slope_per_photon" not in local_fit
            ):
                details.append(
                    {
                        "depth_rule": depth_rule,
                        "parameter": parameter,
                        "preserved": None,
                    }
                )
                continue
            slope_ratio = (
                local_fit["log10_slope_per_photon"]
                / global_fit["log10_slope_per_photon"]
            )
            preserved = bool(global_fit["exponential_decay_detected"]) and (
                bool(local_fit["polynomial"])
                or abs(slope_ratio) <= LOCAL_TO_GLOBAL_MAX_SLOPE_RATIO
            )
            details.append(
                {
                    "depth_rule": depth_rule,
                    "parameter": parameter,
                    "global_exponential_detected": global_fit[
                        "exponential_decay_detected"
                    ],
                    "local_polynomial": local_fit["polynomial"],
                    "local_to_global_slope_ratio": slope_ratio,
                    "preserved": preserved,
                }
            )
    return {
        "details": details,
        "preserved_for_all_parameters_and_shallow_depths": all(
            item["preserved"] is True for item in details
        ),
        "preserved_count": sum(item["preserved"] is True for item in details),
        "evaluated_count": sum(item["preserved"] is not None for item in details),
    }


def deep_local_check(fits: list[dict]) -> list[dict]:
    """Deep control (d = m): is exponential decay detected for the local cost?"""
    return [
        {
            "parameter": fit["parameter"],
            "local_exponential_detected": fit.get("exponential_decay_detected"),
            "local_polynomial": fit.get("polynomial"),
            "log10_slope_per_photon": fit.get("log10_slope_per_photon"),
            "exponential_r_squared": fit.get("exponential_r_squared"),
            "power_law_r_squared": fit.get("power_law_r_squared"),
        }
        for fit in fits
        if fit["depth_rule"] == "m" and fit["cost"] == "local"
    ]


def depth_one_closed_form_check(runs: list[dict]) -> dict:
    """Closed form inside the per-run bootstrap 95% CI, pooled over seeds and first-column cells."""
    result = {}
    for cost in ("global", "local"):
        inside = evaluated = skipped = 0
        for run in runs:
            for row in run["metrics"]["rows"]:
                if row["depth_rule"] != "1":
                    continue
                expected = depth_one_closed_form(cost, row["n_photons"])
                for parameter in ("first_edge_theta", "first_centre_theta"):
                    key = f"{cost}_{parameter}"
                    if row[f"{key}_relative_se"] > UNRELIABLE_RELATIVE_STANDARD_ERROR:
                        skipped += 1
                        continue
                    evaluated += 1
                    inside += (
                        row[f"{key}_variance_ci_low"]
                        <= expected
                        <= row[f"{key}_variance_ci_high"]
                    )
        coverage = inside / evaluated if evaluated else math.nan
        result[cost] = {
            "inside_ci": inside,
            "evaluated": evaluated,
            "skipped_unreliable": skipped,
            "coverage": coverage,
            "passes": coverage >= CLOSED_FORM_MIN_COVERAGE,
        }
    return result


def zero_mean_check(runs: list[dict]) -> dict:
    """Counts of |mean dC| / SE above 2 and 3 over all points, parameters, costs and seeds."""
    z_scores = [
        abs(row[f"{cost}_{parameter}_mean_z"])
        for run in runs
        for row in run["metrics"]["rows"]
        for cost in ("global", "local")
        for parameter in PARAMETERS_WITH_POINT_STATISTICS
        if math.isfinite(row[f"{cost}_{parameter}_mean_z"])
    ]
    total = len(z_scores)
    return {
        "points": total,
        "above_2": sum(z > 2 for z in z_scores),
        "above_3": sum(z > 3 for z in z_scores),
        "chance_rate_above_2": 0.0455,
        "chance_rate_above_3": 0.0027,
        "max_abs_z": max(z_scores),
    }


def plot(rows: list[dict], title: str):
    depth_rules = list(dict.fromkeys(row["depth_rule"] for row in rows))
    figure, axes = plt.subplots(
        2,
        len(depth_rules),
        figsize=(3.4 * len(depth_rules), 6.4),
        squeeze=False,
        sharey=True,
    )
    styles = {
        "first_edge_theta": ("s", ":", "first-column edge θ"),
        "first_centre_theta": ("o", "-", "first-column centre θ"),
        "last_centre_theta": ("^", "--", "last-column centre θ"),
        "mean_theta": ("", "-.", "mean over all θ"),
    }
    for column, depth_rule in enumerate(depth_rules):
        for line, (cost, color) in enumerate(
            (("global", GLOBAL_COLOR), ("local", LOCAL_COLOR))
        ):
            axis = axes[line][column]
            for parameter, (marker, linestyle, label) in styles.items():
                subset = [
                    row
                    for row in rows
                    if (row["depth_rule"], row["cost"], row["parameter"])
                    == (depth_rule, cost, parameter)
                ]
                n = np.array([row["n_photons"] for row in subset])
                mean = np.array([row["variance_mean"] for row in subset])
                std = np.nan_to_num(np.array([row["variance_std"] for row in subset]))
                reliable = np.array([row["reliable"] for row in subset])
                axis.errorbar(
                    n,
                    mean,
                    yerr=np.minimum(std, 0.999 * mean),
                    marker=marker or None,
                    linestyle=linestyle,
                    ms=3,
                    color=color,
                    alpha=0.9,
                    label=label,
                )
                if (~reliable).any():
                    axis.plot(n[~reliable], mean[~reliable], "x", color="black", ms=6)
            if depth_rule == "1":
                n_line = np.arange(2, max(row["n_photons"] for row in rows) + 1)
                axis.plot(
                    n_line,
                    [depth_one_closed_form(cost, n) for n in n_line],
                    color="grey",
                    lw=3,
                    alpha=0.35,
                    label="warm-up closed form",
                )
            axis.set_yscale("log")
            depth_label = "d = m = 2n" if depth_rule == "m" else f"d = {depth_rule}"
            axis.set_title(f"$C_{{{cost[0].upper()}}}$, {depth_label}", fontsize=9)
            if line == 1:
                axis.set_xlabel("number of photons n (modes m = 2n)")
            if column == 0:
                axis.set_ylabel(r"Var$[\partial_\theta C]$ (mean ± sd over seeds)")
    axes[0][0].legend(fontsize=6)
    axes[1][0].legend(fontsize=6)
    characters_per_line = int(16 * figure.get_figwidth())
    figure.suptitle(
        textwrap.fill(
            title + " (× = unreliable, excluded from fits)", characters_per_line
        ),
        fontsize=9,
    )
    return figure


def _write_csv(path: Path, rows: list[dict]) -> None:
    fieldnames = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run-dirs", nargs="+", required=True, type=Path)
    parser.add_argument("--name", required=True, help="Output file stem")
    parser.add_argument(
        "--scope",
        default="MerLin adaptation, reduced-scope validation",
        help="Result-scope label",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    runs = [load_completed_run(path) for path in args.run_dirs]
    if any(run["metrics"]["experiment"] != "photonic_variance" for run in runs):
        raise ValueError("All runs must be photonic_variance runs")
    spaces = {run["config"]["photonic_variance"]["computation_space"] for run in runs}
    if len(spaces) != 1:
        raise ValueError(f"Runs mix computation spaces {spaces}")
    seeds = sorted(run["config"]["seed"] for run in runs)
    if len(set(seeds)) != len(seeds):
        raise ValueError(f"Duplicate seeds {seeds}")
    rows = build_table(runs)
    fits = build_fits(rows)
    checks = {
        "computation_space": spaces.pop().upper(),
        "seeds": seeds,
        "run_dirs": [str(path) for path in args.run_dirs],
        "shallow_contrast": shallow_contrast_checks(fits),
        "deep_local": deep_local_check(fits),
        "depth_one_closed_form": depth_one_closed_form_check(runs),
        "zero_mean": zero_mean_check(runs),
        "faithfulness_violations": sum(
            run["metrics"]["total_faithfulness_violations"] for run in runs
        ),
        "samples_per_point_per_seed": runs[0]["metrics"]["rows"][0]["samples"],
    }
    title = (
        f"P1 photonic mesh, {checks['computation_space']}, threshold detection; {args.scope}; "
        f"seeds {seeds}, {checks['samples_per_point_per_seed']} circuits/point/seed"
    )
    destinations = [args.run_dirs[0], RESULTS_DIR]
    write_figure_and_table(plot(rows, title), rows, args.name, destinations)
    for directory in destinations:
        _write_csv(Path(directory) / f"{args.name}_fits.csv", fits)
        (Path(directory) / f"{args.name}_checks.json").write_text(
            json.dumps(checks, indent=2) + "\n", encoding="utf-8"
        )
    logging.info("CHECKS | %s", json.dumps(checks, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
