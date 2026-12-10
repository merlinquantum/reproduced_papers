"""E1 / Fig. 2: warm-up gradient variances across seeds against the closed forms.

Reads ``metrics.json`` of one or more completed ``warmup_variance`` runs
(one per seed) and writes ``e1_warmup_variance.{png,csv}`` to the first run
directory and to ``results/``. Points whose exact relative standard error
(``lib/estimator_error.py``) exceeds ``--reliable-rse`` are drawn hollow and
flagged ``reliable = False`` in the table. The Fig. 2 landscape figure of the
first run is copied to ``results/e1_fig2_landscape.png``.

Usage (repo root)::

    python papers/cost_function_barren_plateaus/utils/plot_fig2_warmup.py \\
        --run-dirs <run_seed1> <run_seed11> <run_seed12>
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import _paths  # noqa: F401
import matplotlib.pyplot as plt
import numpy as np
from cost_function_barren_plateaus.lib.aggregate import (
    load_completed_run,
    seed_statistics,
)
from cost_function_barren_plateaus.lib.estimator_error import (
    warmup_global_relative_standard_error,
    warmup_local_relative_standard_error,
)
from cost_function_barren_plateaus.lib.figure_output import (
    RESULTS_DIR,
    write_figure_and_table,
)
from cost_function_barren_plateaus.lib.plotting import GLOBAL_COLOR, LOCAL_COLOR

RSE_FUNCTIONS = {
    "global": warmup_global_relative_standard_error,
    "local": warmup_local_relative_standard_error,
}


def build_table(runs: list[dict], reliable_rse: float) -> list[dict]:
    """One row per (n, cost) with seed statistics, closed form and reliability."""
    rows = []
    n_values = [row["n_qubits"] for row in runs[0]["metrics"]["rows"]]
    for run in runs[1:]:
        if [row["n_qubits"] for row in run["metrics"]["rows"]] != n_values:
            raise ValueError(f"{run['run_dir']} has a different n grid")
    for index, n_qubits in enumerate(n_values):
        for cost in ("global", "local"):
            per_seed = [run["metrics"]["rows"][index] for run in runs]
            samples = per_seed[0]["samples"]
            stats = seed_statistics([row[f"{cost}_variance"] for row in per_seed])
            closed_form = per_seed[0][f"{cost}_closed_form"]
            rse = RSE_FUNCTIONS[cost](n_qubits, samples)
            rows.append(
                {
                    "n_qubits": n_qubits,
                    "cost": cost,
                    "seeds": stats["n"],
                    "samples_per_seed": samples,
                    "variance_mean": stats["mean"],
                    "variance_std": stats["std"],
                    "variance_min": stats["min"],
                    "variance_max": stats["max"],
                    "closed_form": closed_form,
                    "mean_over_closed_form": stats["mean"] / closed_form,
                    "seeds_with_closed_form_in_ci": sum(
                        bool(row[f"{cost}_closed_form_in_ci"]) for row in per_seed
                    ),
                    "estimator_relative_se_per_seed": rse,
                    "reliable": rse <= reliable_rse,
                }
            )
    return rows


def plot(rows: list[dict], n_seeds: int):
    figure, axis = plt.subplots(figsize=(5.6, 4.0))
    for cost, color in (("global", GLOBAL_COLOR), ("local", LOCAL_COLOR)):
        subset = [row for row in rows if row["cost"] == cost]
        n = np.array([row["n_qubits"] for row in subset])
        mean = np.array([row["variance_mean"] for row in subset])
        std = np.nan_to_num(np.array([row["variance_std"] for row in subset]))
        reliable = np.array([row["reliable"] for row in subset])
        axis.plot(
            n,
            [row["closed_form"] for row in subset],
            "-",
            color=color,
            lw=1,
            label=f"$C_{{{cost[0].upper()}}}$ closed form",
        )
        for mask, face in ((reliable, color), (~reliable, "none")):
            axis.errorbar(
                n[mask],
                mean[mask],
                yerr=np.minimum(std[mask], 0.999 * mean[mask]),
                fmt="o",
                color=color,
                markerfacecolor=face,
                capsize=2,
            )
    axis.plot([], [], "ko", markerfacecolor="none", label="estimator rel. SE > 0.25")
    axis.set_yscale("log")
    axis.set_xlabel("number of qubits n")
    axis.set_ylabel(r"Var$[\partial_{\theta^1} C]$ (mean ± sd over seeds)")
    axis.set_title(
        f"E1 warm-up (Fig. 2 text), paper-accurate, {n_seeds} seeds", fontsize=9
    )
    axis.legend(fontsize=7)
    return figure


def plot_landscape(landscape_path: Path):
    """Fig. 2: C_G and C_L on the (theta_1, theta_2) slice for each stored n."""
    data = np.load(landscape_path)
    grid = data["grid"]
    theta_1, theta_2 = np.meshgrid(grid, grid, indexing="ij")
    scatter = data["scatter"]
    n_values = sorted(
        int(key.split("_n")[-1])
        for key in data.files
        if key.startswith("global_surface_n")
    )
    figure = plt.figure(figsize=(10, 4.4))
    colors = ("tab:blue", "tab:orange")
    for panel, cost in enumerate(("global", "local"), start=1):
        axis = figure.add_subplot(1, 2, panel, projection="3d")
        for n_qubits, color in zip(n_values, colors):
            axis.plot_surface(
                theta_1,
                theta_2,
                data[f"{cost}_surface_n{n_qubits}"],
                alpha=0.35,
                color=color,
            )
            axis.scatter(
                scatter[:, 0],
                scatter[:, 1],
                data[f"{cost}_points_n{n_qubits}"],
                s=3,
                color=color,
            )
        axis.set_xlabel(r"$\theta_1$")
        axis.set_ylabel(r"$\theta_2$")
        axis.set_title(f"$C_{{{cost[0].upper()}}}$", fontsize=10)
    handles = [
        plt.Line2D([], [], color=color, lw=6, alpha=0.5, label=f"n = {n_qubits}")
        for n_qubits, color in zip(n_values, colors)
    ]
    figure.legend(handles=handles, loc="lower center", ncol=len(handles), fontsize=8)
    figure.suptitle(
        "E1 / Fig. 2 landscape slice (first half of angles = θ1, rest = θ2; "
        "declared choice), single seed: 200 uniform random points",
        fontsize=9,
    )
    return figure


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run-dirs", nargs="+", required=True, type=Path)
    parser.add_argument("--reliable-rse", type=float, default=0.25)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    runs = [load_completed_run(path) for path in args.run_dirs]
    for run in runs:
        if run["metrics"]["experiment"] != "warmup_variance":
            raise ValueError(f"{run['run_dir']} is not a warmup_variance run")
    rows = build_table(runs, args.reliable_rse)
    write_figure_and_table(
        plot(rows, len(runs)),
        rows,
        "e1_warmup_variance",
        [args.run_dirs[0], RESULTS_DIR],
    )
    landscape_figure = plot_landscape(args.run_dirs[0] / "fig2_landscape.npz")
    for directory in (args.run_dirs[0], RESULTS_DIR):
        landscape_figure.savefig(directory / "e1_fig2_landscape.png", dpi=200)
        logging.info("ARTIFACT_WRITTEN | path=%s", directory / "e1_fig2_landscape.png")
    plt.close(landscape_figure)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
