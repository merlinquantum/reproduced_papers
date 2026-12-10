"""E7: gradient variance of C_G' and C_L' on the RY-CZ autoencoder ansatz across seeds.

Reads completed ``autoencoder_variance`` runs (one per seed) and writes
``e7_autoencoder_variance.{png,csv}`` and ``e7_autoencoder_variance_fits.csv``
to the first run directory and ``results/``.

Usage (repo root)::

    python papers/cost_function_barren_plateaus/utils/plot_autoencoder_variance.py \\
        --run-dirs <seed7> <seed11> <seed12>
"""

from __future__ import annotations

import argparse
import csv
import logging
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


def build_table(runs: list[dict]) -> list[dict]:
    keyed: dict[tuple, list[dict]] = {}
    for run in runs:
        for row in run["metrics"]["rows"]:
            keyed.setdefault((row["parameter_rule"], row["n_b"]), []).append(row)
    rows = []
    for (rule, n_b), group in sorted(keyed.items()):
        if len(group) != len(runs):
            raise ValueError(f"Point {rule}, n_B={n_b} missing in some seed")
        for cost in ("global", "local"):
            stats = seed_statistics([row[f"{cost}_variance"] for row in group])
            rows.append(
                {
                    "parameter_rule": rule,
                    "parameter_index": group[0]["parameter_index"],
                    "n_b": n_b,
                    "cost": cost,
                    "seeds": stats["n"],
                    "samples_per_seed": group[0]["samples"],
                    "variance_mean": stats["mean"],
                    "variance_std": stats["std"],
                    "variance_min": stats["min"],
                    "variance_max": stats["max"],
                }
            )
    return rows


def build_fits(rows: list[dict]) -> list[dict]:
    fits = []
    for rule in sorted({row["parameter_rule"] for row in rows}):
        for cost in ("global", "local"):
            subset = [
                r for r in rows if r["parameter_rule"] == rule and r["cost"] == cost
            ]
            n_b = np.array([r["n_b"] for r in subset], float)
            variance = np.array([r["variance_mean"] for r in subset])
            exponential, power = (
                fit_log_linear(n_b, variance),
                fit_log_log(n_b, variance),
            )
            fits.append(
                {
                    "parameter_rule": rule,
                    "cost": cost,
                    "log10_slope_per_trash_qubit": exponential["slope"],
                    "exponential_r_squared": exponential["r_squared"],
                    "power_law_exponent": power["exponent"],
                    "power_law_r_squared": power["r_squared"],
                }
            )
    return fits


def plot(rows: list[dict], n_seeds: int):
    figure, axis = plt.subplots(figsize=(5.6, 4.0))
    for rule, marker in zip(sorted({r["parameter_rule"] for r in rows}), "os^"):
        for cost, color in (("global", GLOBAL_COLOR), ("local", LOCAL_COLOR)):
            subset = [
                r for r in rows if r["parameter_rule"] == rule and r["cost"] == cost
            ]
            mean = np.array([r["variance_mean"] for r in subset])
            std = np.nan_to_num(np.array([r["variance_std"] for r in subset]))
            axis.errorbar(
                [r["n_b"] for r in subset],
                mean,
                yerr=np.minimum(std, 0.999 * mean),
                fmt=marker + "-",
                ms=3,
                color=color,
                label=f"$C_{{{cost[0].upper()}}}'$, {rule} parameter",
            )
    axis.set_yscale("log")
    axis.set_xlabel("$n_B$ (trash qubits)")
    axis.set_ylabel(r"Var$[\partial_\theta C']$ (mean ± sd over seeds)")
    axis.set_title(
        f"E7 RY-CZ autoencoder ansatz, L = 2; paper-accurate ansatz, {n_seeds} seed(s)",
        fontsize=9,
    )
    axis.legend(fontsize=6)
    return figure


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run-dirs", nargs="+", required=True, type=Path)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    runs = [load_completed_run(path) for path in args.run_dirs]
    if any(run["metrics"]["experiment"] != "autoencoder_variance" for run in runs):
        raise ValueError("All runs must be autoencoder_variance runs")
    rows = build_table(runs)
    fits = build_fits(rows)
    destinations = [args.run_dirs[0], RESULTS_DIR]
    write_figure_and_table(
        plot(rows, len(runs)), rows, "e7_autoencoder_variance", destinations
    )
    for directory in destinations:
        with (Path(directory) / "e7_autoencoder_variance_fits.csv").open(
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
