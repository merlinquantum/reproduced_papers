"""E5 / Supp. Note 9: faithfulness C_L' <= C_G' <= n_B C_L' across seeds.

Reads completed ``faithfulness`` runs (one per seed) and writes
``e5_faithfulness.{png,csv}`` to the first run directory and ``results/``.

Usage (repo root)::

    python papers/cost_function_barren_plateaus/utils/plot_faithfulness.py \\
        --run-dirs <run_seed5> <run_seed11> <run_seed12>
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
from cost_function_barren_plateaus.lib.plotting import GLOBAL_COLOR, LOCAL_COLOR


def build_table(runs: list[dict]) -> list[dict]:
    """Per n_B: violations summed over seeds, mean costs and smallest margins."""
    rows = []
    n_b_values = [row["n_b"] for row in runs[0]["metrics"]["rows"]]
    for index, n_b in enumerate(n_b_values):
        group = [run["metrics"]["rows"][index] for run in runs]
        if any(row["n_b"] != n_b for row in group):
            raise ValueError("Runs have different n_B grids")
        global_stats = seed_statistics([row["mean_global_cost"] for row in group])
        local_stats = seed_statistics([row["mean_local_cost"] for row in group])
        rows.append(
            {
                "n_b": n_b,
                "seeds": len(group),
                "draws_total": sum(row["samples"] for row in group),
                "violations_total": sum(row["violations"] for row in group),
                "mean_global_cost": global_stats["mean"],
                "mean_global_cost_std": global_stats["std"],
                "mean_local_cost": local_stats["mean"],
                "mean_local_cost_std": local_stats["std"],
                "min_lower_margin": min(row["min_lower_margin"] for row in group),
                "min_upper_margin": min(row["min_upper_margin"] for row in group),
            }
        )
    return rows


def plot(rows: list[dict], n_seeds: int):
    figure, axis = plt.subplots(figsize=(5.4, 3.8))
    n_b = [row["n_b"] for row in rows]
    axis.errorbar(
        n_b,
        [row["mean_global_cost"] for row in rows],
        yerr=[row["mean_global_cost_std"] for row in rows],
        fmt="o-",
        color=GLOBAL_COLOR,
        label="mean $C_G'$",
    )
    axis.errorbar(
        n_b,
        [row["mean_local_cost"] for row in rows],
        yerr=[row["mean_local_cost_std"] for row in rows],
        fmt="s-",
        color=LOCAL_COLOR,
        label="mean $C_L'$",
    )
    axis.set_xscale("log")
    axis.set_xlabel("$n_B$")
    axis.set_ylabel("cost at random parameters")
    total = sum(row["violations_total"] for row in rows)
    draws = sum(row["draws_total"] for row in rows)
    axis.set_title(
        f"E5 faithfulness, paper-accurate, {n_seeds} seeds: "
        f"{total} violations in {draws} draws",
        fontsize=9,
    )
    axis.legend(fontsize=8)
    return figure


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run-dirs", nargs="+", required=True, type=Path)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    runs = [load_completed_run(path) for path in args.run_dirs]
    if any(run["metrics"]["experiment"] != "faithfulness" for run in runs):
        raise ValueError("All runs must be faithfulness runs")
    rows = build_table(runs)
    write_figure_and_table(
        plot(rows, len(runs)), rows, "e5_faithfulness", [args.run_dirs[0], RESULTS_DIR]
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
