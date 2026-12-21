"""E6 / Theorems 1-2: Haar-block ALA gradient variances across seeds against F_n and G_n.

Reads completed ``haar_variance`` runs that share one configuration except the
seed, and writes ``<name>.{png,csv}`` plus ``<name>_fits.csv`` to the first run
directory and ``results/``. A series is one depth L at fixed L, or the single
series L = n for the deep control.

Usage (repo root)::

    python papers/cost_function_barren_plateaus/utils/plot_theorems_haar_variance.py \\
        --name e6_haar_variance_first_layer --run-dirs <seed6> <seed11> <seed12>
"""

from __future__ import annotations

import argparse
import csv
import logging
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

BOUND_KEYS = {"global": "theorem1_upper_bound", "local": "theorem2_lower_bound"}
CONSISTENT_KEYS = {
    "global": "global_consistent_with_theorem1",
    "local": "local_consistent_with_theorem2",
}


def build_table(runs: list[dict]) -> list[dict]:
    """One row per (n, L, cost): seed statistics, bound, consistency and mean z-score."""
    keyed: dict[tuple, list[dict]] = {}
    for run in runs:
        for row in run["metrics"]["rows"]:
            keyed.setdefault((row["n_qubits"], row["layers"]), []).append(row)
    deep = all(n == layers for n, layers in keyed)
    rows = []
    for (n_qubits, layers), group in sorted(keyed.items()):
        if len(group) != len(runs):
            raise ValueError(f"Point n={n_qubits}, L={layers} missing in some seed")
        for cost in ("global", "local"):
            stats = seed_statistics([row[f"{cost}_variance"] for row in group])
            z_scores = [
                abs(row[f"{cost}_mean"]) / row[f"{cost}_mean_standard_error"]
                for row in group
            ]
            rows.append(
                {
                    "series": "L=n" if deep else f"L={layers}",
                    "n_qubits": n_qubits,
                    "layers": layers,
                    "cost": cost,
                    "seeds": stats["n"],
                    "samples_per_seed": group[0]["samples"],
                    "variance_mean": stats["mean"],
                    "variance_std": stats["std"],
                    "bound": group[0][BOUND_KEYS[cost]],
                    "bound_kind": "upper (Thm 1)"
                    if cost == "global"
                    else "lower (Thm 2)",
                    "seeds_consistent_with_bound": sum(
                        bool(row[CONSISTENT_KEYS[cost]]) for row in group
                    ),
                    "max_abs_mean_z": max(z_scores),
                    "single_layer_exact_local": group[0].get("single_layer_exact_local")
                    if cost == "local"
                    else None,
                }
            )
    return rows


def build_fits(rows: list[dict]) -> list[dict]:
    """Exponential (log10 Var vs n) and power-law fits of the seed-mean variance per series."""
    fits = []
    for series in sorted({row["series"] for row in rows}):
        for cost in ("global", "local"):
            subset = [r for r in rows if r["series"] == series and r["cost"] == cost]
            if len(subset) < 3:
                continue
            n = np.array([r["n_qubits"] for r in subset], float)
            variance = np.array([r["variance_mean"] for r in subset])
            exponential, power = fit_log_linear(n, variance), fit_log_log(n, variance)
            fits.append(
                {
                    "series": series,
                    "cost": cost,
                    "n_min": int(n.min()),
                    "n_max": int(n.max()),
                    "log10_slope_per_qubit": exponential["slope"],
                    "exponential_r_squared": exponential["r_squared"],
                    "power_law_exponent": power["exponent"],
                    "power_law_r_squared": power["r_squared"],
                }
            )
    return fits


def plot(rows: list[dict], title: str):
    series_values = sorted({row["series"] for row in rows})
    figure, axes = plt.subplots(
        1, len(series_values), figsize=(3.6 * len(series_values), 3.6), squeeze=False
    )
    for axis, series in zip(axes[0], series_values):
        for cost, color in (("global", GLOBAL_COLOR), ("local", LOCAL_COLOR)):
            subset = [r for r in rows if r["series"] == series and r["cost"] == cost]
            n = np.array([r["n_qubits"] for r in subset])
            mean = np.array([r["variance_mean"] for r in subset])
            std = np.nan_to_num(np.array([r["variance_std"] for r in subset]))
            axis.errorbar(
                n,
                mean,
                yerr=np.minimum(std, 0.999 * mean),
                fmt="o-",
                ms=3,
                color=color,
                label=f"$C_{{{cost[0].upper()}}}$ sampled",
            )
            bound = np.array([r["bound"] for r in subset], float)
            # F_n >= 1 or G_n = 0 says nothing about the variance (e.g. at L = n),
            # so only informative bound values are drawn and listed in the legend.
            informative = (bound > 0) & (bound < 1)
            if informative.any():
                axis.plot(
                    n[informative],
                    bound[informative],
                    "--",
                    color=color,
                    label="$F_n$ (upper)" if cost == "global" else "$G_n$ (lower)",
                )
        axis.set_yscale("log")
        axis.set_xlabel("number of qubits n")
        axis.set_title(series, fontsize=9)
    axes[0][0].set_ylabel(r"Var$[\partial_\nu C]$ (mean ± sd over seeds)")
    axes[0][0].legend(fontsize=7)
    characters_per_line = int(16 * figure.get_figwidth())
    figure.suptitle(textwrap.fill(title, characters_per_line), fontsize=9)
    figure.tight_layout()
    return figure


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run-dirs", nargs="+", required=True, type=Path)
    parser.add_argument("--name", required=True, help="Output file stem")
    parser.add_argument("--scope", default="paper-accurate", help="Result-scope label")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    runs = [load_completed_run(path) for path in args.run_dirs]
    if any(run["metrics"]["experiment"] != "haar_variance" for run in runs):
        raise ValueError("All runs must be haar_variance runs")
    target_layers = {run["config"]["haar_variance"]["target_layer"] for run in runs}
    if len(target_layers) != 1:
        raise ValueError(f"Runs mix target layers {target_layers}")
    rows = build_table(runs)
    fits = build_fits(rows)
    title = (
        f"E6 Haar-block ALA (m = 2), target block in {target_layers.pop()} layer; "
        f"{args.scope}, {len(runs)} seed(s), "
        f"{runs[0]['metrics']['rows'][0]['samples']} circuits/point"
    )
    destinations = [args.run_dirs[0], RESULTS_DIR]
    write_figure_and_table(plot(rows, title), rows, args.name, destinations)
    if fits:
        for directory in destinations:
            with (Path(directory) / f"{args.name}_fits.csv").open(
                "w", newline="", encoding="utf-8"
            ) as handle:
                writer = csv.DictWriter(handle, fieldnames=list(fits[0]))
                writer.writeheader()
                writer.writerows(fits)
        for fit in fits:
            logging.info("FIT | %s", fit)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
