#!/usr/bin/env python3
"""Compare Pegasos QKA, nested dual alignment and an RBF SVM across training sizes.

Usage, from the paper folder::

    python utils/compare_methods.py results/comparison_cost_scaling \
        --kernel qubit outdir/<pegasos run> outdir/<dual run> \
        --kernel photonic outdir/<pegasos run> outdir/<dual run> \
        --classical outdir/<rbf run>

Every run must come from a ``stationary_10q_scaling*`` config: its variants are
named ``<setting>_rows_<M>``. The script reads ``metrics.json``,
``trajectories.npz``, ``run_status.json`` and (for wall-clock time only)
``run.log``; it writes ``<output>.md`` and ``<output>.png`` and copies both into
every run directory. It applies the decision rule frozen in ``LOG.md`` ("Phase 5
Comparison Plan").
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import re
import shutil
import statistics
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.ticker import NullFormatter  # noqa: E402

logger = logging.getLogger(__name__)

EXPECTED_SEEDS = list(range(10))
MIN_SEEDS_REACHING_TARGET = 8
COST_METRIC = "kernel_evaluations_to_test_accuracy_95"
_VARIANT_PATTERN = re.compile(r"^(?P<setting>.+)_rows_(?P<rows>\d+)$")
_LOG_TIME_PATTERN = re.compile(
    r"^(\S+Z) \[INFO\] (TRAINING_STARTED|EVALUATION_COMPLETED)"
)
_LOG_VARIANT_PATTERN = re.compile(r"EVALUATION_COMPLETED \| variant=(\S+) ")


def load_run(run_dir: Path) -> dict:
    """Load one completed run and index its variants by setting and size.

    Parameters
    ----------
    run_dir : pathlib.Path
        Run directory holding ``metrics.json``, ``run_status.json`` and
        ``run.log``.

    Returns
    -------
    dict
        ``run_dir``, ``experiment``, ``cells`` (``{(setting, rows): per-seed
        list}``) and ``wall_clock`` (``{(setting, rows): seconds}``).

    Raises
    ------
    ValueError
        If the run is not ``COMPLETED``, a variant name does not follow
        ``<setting>_rows_<M>``, or a variant does not hold exactly the expected
        seeds with a finite ``final_test_accuracy``.
    """
    status = json.loads((run_dir / "run_status.json").read_text())
    if status["status"] != "COMPLETED":
        raise ValueError(f"{run_dir} has status {status['status']}")
    metrics = json.loads((run_dir / "metrics.json").read_text())
    cells = {}
    for variant_name, variant in metrics["variants"].items():
        match = _VARIANT_PATTERN.match(variant_name)
        if match is None:
            raise ValueError(f"{run_dir}: unexpected variant name {variant_name!r}")
        per_seed = variant["per_seed"]
        seeds = [seed_summary["seed"] for seed_summary in per_seed]
        if seeds != EXPECTED_SEEDS:
            raise ValueError(f"{run_dir}/{variant_name}: seeds {seeds}")
        for seed_summary in per_seed:
            if not math.isfinite(float(seed_summary["final_test_accuracy"])):
                raise ValueError(f"{run_dir}/{variant_name}: non-finite accuracy")
        cells[(match["setting"], int(match["rows"]))] = per_seed
    return {
        "run_dir": run_dir,
        "experiment": metrics["experiment"],
        "cells": cells,
        "wall_clock": _variant_wall_clock(run_dir),
    }


def _variant_wall_clock(run_dir: Path) -> dict:
    """Return seconds spent on each variant, from ``run.log`` timestamps."""
    wall_clock = {}
    previous_time = None
    for line in (run_dir / "run.log").read_text().splitlines():
        match = _LOG_TIME_PATTERN.match(line)
        if match is None:
            continue
        event_time = datetime.strptime(match[1], "%Y-%m-%dT%H:%M:%SZ")
        variant_match = _LOG_VARIANT_PATTERN.search(line)
        if variant_match is not None:
            name_match = _VARIANT_PATTERN.match(variant_match[1])
            key = (name_match["setting"], int(name_match["rows"]))
            wall_clock[key] = (event_time - previous_time).total_seconds()
        previous_time = event_time
    return wall_clock


def mean_and_std(values: list[float]) -> tuple[float, float]:
    """Return the mean and sample standard deviation (``nan`` for one value)."""
    if not values:
        return math.nan, math.nan
    spread = statistics.stdev(values) if len(values) > 1 else math.nan
    return statistics.fmean(values), spread


def summarize_cell(per_seed: list[dict]) -> dict:
    """Aggregate one method at one training size over its seeds.

    Parameters
    ----------
    per_seed : list[dict]
        Per-seed summaries from ``metrics.json``.

    Returns
    -------
    dict
        ``accuracy`` and ``cost`` as ``(mean, std)``, ``reached`` (seeds whose
        test accuracy reached 95%), ``total_cost`` (mean training kernel
        evaluations of the whole run; ``nan`` for a model without a kernel
        counter) and ``distinct_accuracies``.
    """
    accuracies = [float(seed["final_test_accuracy"]) for seed in per_seed]
    costs = [
        float(seed[COST_METRIC])
        for seed in per_seed
        if seed.get(COST_METRIC) is not None
    ]
    totals = [
        float(seed["training_kernel_evaluations"])
        for seed in per_seed
        if "training_kernel_evaluations" in seed
    ]
    return {
        "accuracy": mean_and_std(accuracies),
        "cost": mean_and_std(costs),
        "reached": len(costs),
        "total_cost": statistics.fmean(totals) if totals else math.nan,
        "distinct_accuracies": len(set(accuracies)),
    }


def dual_accuracy_at_budget(dual_run: dict, key: tuple, budget: float):
    """Return the dual method's test accuracy within a kernel-evaluation budget.

    Parameters
    ----------
    dual_run : dict
        Run loaded by `load_run`.
    key : tuple
        ``(setting, rows)`` of the dual variant.
    budget : float
        Training kernel evaluations allowed.

    Returns
    -------
    float or None
        Mean over seeds of the test accuracy at the last outer iteration whose
        cumulative training kernel evaluations do not exceed ``budget``;
        ``None`` when no iteration fits for any seed.
    """
    trajectories = np.load(dual_run["run_dir"] / "trajectories.npz")
    variant_name = f"{key[0]}_rows_{key[1]}"
    accuracies = []
    for seed in EXPECTED_SEEDS:
        prefix = f"{variant_name}/seed_{seed}"
        cumulative = trajectories[f"{prefix}/training_kernel_evaluations"]
        evaluation_steps = trajectories[f"{prefix}/evaluation_steps"]
        test_accuracy = trajectories[f"{prefix}/test_accuracy"]
        # evaluation_steps are 1-based outer iterations.
        affordable = cumulative[evaluation_steps - 1] <= budget
        if affordable.any():
            accuracies.append(float(test_accuracy[affordable][-1]))
    if not accuracies:
        return None
    if len(accuracies) != len(EXPECTED_SEEDS):
        raise ValueError(f"{variant_name}: budget {budget} fits only some seeds")
    return statistics.fmean(accuracies)


def log_log_slope(sizes: list[int], costs: list[float]) -> float:
    """Return the least-squares slope of ``log(cost)`` against ``log(size)``."""
    return float(np.polyfit(np.log(sizes), np.log(costs), 1)[0])


def decide(pegasos_cells: dict, dual_cells: dict, sizes: list[int]) -> str:
    """Apply the decision rule of the Phase 5 comparison plan to one variant.

    Parameters
    ----------
    pegasos_cells, dual_cells : dict
        ``{rows: summarize_cell(...)}`` of one Pegasos setting and of the dual
        method.
    sizes : list[int]
        Training sizes, ascending.

    Returns
    -------
    str
        ``SUPPORTED``, ``PARTIALLY_SUPPORTED`` or ``UNSUPPORTED`` with the
        conditions that decided it.
    """
    cheaper_beyond_std = []
    reliable = []
    accuracy_not_lower = []
    ratios = []
    for rows in sizes:
        pegasos, dual = pegasos_cells[rows], dual_cells[rows]
        pegasos_cost, pegasos_cost_std = pegasos["cost"]
        dual_cost = dual["cost"][0]
        cheaper_beyond_std.append(dual_cost - pegasos_cost > pegasos_cost_std)
        reliable.append(pegasos["reached"] >= MIN_SEEDS_REACHING_TARGET)
        accuracy_gap = dual["accuracy"][0] - pegasos["accuracy"][0]
        accuracy_not_lower.append(accuracy_gap <= pegasos["accuracy"][1])
        ratios.append(dual_cost / pegasos_cost)
    ratio_grows = all(later > earlier for earlier, later in zip(ratios, ratios[1:]))
    large = [index for index, rows in enumerate(sizes) if rows >= 100]
    facts = (
        f"cheaper by more than one standard deviation at "
        f"{sum(cheaper_beyond_std)} of {len(sizes)} sizes; at least "
        f"{MIN_SEEDS_REACHING_TARGET} seeds reach 95% at {sum(reliable)} of "
        f"{len(sizes)}; final accuracy not below the dual one by more than its "
        f"standard deviation at {sum(accuracy_not_lower)} of {len(sizes)}; ratio "
        f"{'grows' if ratio_grows else 'does not grow'} with M"
    )
    if any(ratios[index] < 1 for index in large):
        return f"UNSUPPORTED ({facts})"
    # A final accuracy below the dual one by more than its spread counts as
    # lower reliability (amendment of the comparison plan, stricter reading).
    if (
        all(cheaper_beyond_std)
        and all(reliable)
        and all(accuracy_not_lower)
        and ratio_grows
    ):
        return f"SUPPORTED ({facts})"
    if all(ratios[index] > 1 for index in large):
        return f"PARTIALLY_SUPPORTED ({facts})"
    return f"UNSUPPORTED ({facts})"


def _format_pair(pair: tuple[float, float], scale: float, digits: int) -> str:
    mean, spread = pair
    if math.isnan(mean):
        return "n/a"
    spread_text = "n/a" if math.isnan(spread) else f"{spread * scale:.{digits}f}"
    return f"{mean * scale:.{digits}f} ± {spread_text}"


def build_report(kernels: list[dict], classical: dict) -> tuple[str, dict]:
    """Build the comparison table and the series plotted in the figure.

    Parameters
    ----------
    kernels : list[dict]
        One entry per kernel: ``label``, ``pegasos`` and ``dual`` (runs loaded
        by `load_run`).
    classical : dict
        RBF SVM run loaded by `load_run`.

    Returns
    -------
    tuple of (str, dict)
        Markdown text, and ``{kernel label: {series name: {rows: cell}}}``.
    """
    lines = [
        "Comparison: Pegasos QKA against nested dual alignment and an RBF SVM, by "
        "number of training rows M (added comparison, simulated, exact kernel "
        "values; the photonic kernel is the MerLin adaptation, not the paper's "
        "method).",
        "",
        "Cells: mean ± sample standard deviation over seeds 0 to 9. Cost = training "
        "kernel evaluations when the test accuracy (25 rows) first reaches 95%, "
        "over the seeds that reach it. The dual method and the RBF SVM are "
        "deterministic given the rows, so their spread is not a seed spread. "
        "Wall-clock: laptop CPU, all 10 seeds, per-step test evaluation included.",
        "",
        "Runs: "
        + "; ".join(
            f"{run['experiment']} = {run['run_dir'].name}"
            for kernel in kernels
            for run in (kernel["pegasos"], kernel["dual"])
        )
        + f"; {classical['experiment']} = {classical['run_dir'].name}.",
        "",
    ]
    series = {}
    classical_setting = next(iter(classical["cells"]))[0]
    for kernel in kernels:
        pegasos_run, dual_run = kernel["pegasos"], kernel["dual"]
        dual_setting = next(iter(dual_run["cells"]))[0]
        sizes = sorted(rows for setting, rows in dual_run["cells"])
        dual_cells = {
            rows: summarize_cell(dual_run["cells"][(dual_setting, rows)])
            for rows in sizes
        }
        classical_cells = {
            rows: summarize_cell(classical["cells"][(classical_setting, rows)])
            for rows in sizes
        }
        pegasos_settings = list(
            dict.fromkeys(setting for setting, _ in pegasos_run["cells"])
        )
        kernel_series = {
            f"dual ({dual_setting})": dual_cells,
            "RBF SVM": classical_cells,
        }
        lines += [
            f"## {kernel['label']} kernel",
            "",
            "| M | System | Seeds run | Final test accuracy (%) | Seeds reaching 95% | "
            "Cost to 95% | Total training cost | Dual cost / Pegasos cost | "
            "Dual accuracy at the Pegasos budget (%) | Wall-clock (s) |",
            "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        decisions = []
        for setting in pegasos_settings:
            pegasos_cells = {
                rows: summarize_cell(pegasos_run["cells"][(setting, rows)])
                for rows in sizes
            }
            kernel_series[f"Pegasos ({setting})"] = pegasos_cells
            decisions.append((setting, decide(pegasos_cells, dual_cells, sizes)))
        for rows in sizes:
            for setting in pegasos_settings:
                cell = kernel_series[f"Pegasos ({setting})"][rows]
                dual_cost = dual_cells[rows]["cost"][0]
                ratio = dual_cost / cell["cost"][0]
                margin = dual_cost - cell["cost"][0]
                distinguishable = (
                    "" if margin > cell["cost"][1] else " (within one std)"
                )
                at_budget = dual_accuracy_at_budget(
                    dual_run, (dual_setting, rows), cell["total_cost"]
                )
                at_budget_text = (
                    "no model" if at_budget is None else f"{at_budget * 100:.1f}"
                )
                lines.append(
                    f"| {rows} | Pegasos QKA, `{setting}` | {len(EXPECTED_SEEDS)} | "
                    f"{_format_pair(cell['accuracy'], 100, 1)} | {cell['reached']} | "
                    f"{_format_pair(cell['cost'], 1, 0)} | {cell['total_cost']:.0f} | "
                    f"{ratio:.1f}{distinguishable} | {at_budget_text} | "
                    f"{pegasos_run['wall_clock'][(setting, rows)]:.0f} |"
                )
            dual = dual_cells[rows]
            lines.append(
                f"| {rows} | Nested dual alignment, `{dual_setting}` | "
                f"{len(EXPECTED_SEEDS)} | {_format_pair(dual['accuracy'], 100, 1)} | "
                f"{dual['reached']} | {_format_pair(dual['cost'], 1, 0)} | "
                f"{dual['total_cost']:.0f} | | | "
                f"{dual_run['wall_clock'][(dual_setting, rows)]:.0f} |"
            )
            rbf = classical_cells[rows]
            lines.append(
                f"| {rows} | RBF SVM (no quantum kernel) | {len(EXPECTED_SEEDS)} | "
                f"{_format_pair(rbf['accuracy'], 100, 1)} | n/a | n/a | n/a | | | "
                f"{classical['wall_clock'][(classical_setting, rows)]:.0f} |"
            )
        lines.append("")
        dual_slope = log_log_slope(
            sizes, [dual_cells[rows]["cost"][0] for rows in sizes]
        )
        lines.append(
            f"Slope of log cost against log M: nested dual alignment {dual_slope:.2f}"
            + "".join(
                "; Pegasos `{}` {:.2f}".format(
                    setting,
                    log_log_slope(
                        sizes,
                        [
                            kernel_series[f"Pegasos ({setting})"][rows]["cost"][0]
                            for rows in sizes
                        ],
                    ),
                )
                for setting in pegasos_settings
            )
            + "."
        )
        lines.append("")
        for setting, decision in decisions:
            lines.append(f"Decision rule, Pegasos `{setting}`: {decision}.")
        lines.append("")
        series[kernel["label"]] = kernel_series
    return "\n".join(lines), series


def plot_report(series: dict, figure_path: Path) -> None:
    """Plot cost to 95% and final test accuracy against the training size.

    Parameters
    ----------
    series : dict
        Second value returned by `build_report`.
    figure_path : pathlib.Path
        PNG file to write.
    """
    figure, axes = plt.subplots(
        2, len(series), figsize=(6 * len(series), 8), squeeze=False, sharex=True
    )
    markers = ("o", "s", "^", "D", "v")
    for column, (kernel_label, kernel_series) in enumerate(series.items()):
        cost_axis, accuracy_axis = axes[0][column], axes[1][column]
        for index, (name, cells) in enumerate(kernel_series.items()):
            sizes = sorted(cells)
            style = {"marker": markers[index], "capsize": 3, "label": name}
            accuracy = np.array([cells[rows]["accuracy"] for rows in sizes]) * 100
            accuracy_axis.errorbar(sizes, accuracy[:, 0], yerr=accuracy[:, 1], **style)
            cost = np.array([cells[rows]["cost"] for rows in sizes])
            if np.isnan(cost[:, 0]).all():
                # Keep the color cycle aligned between the two rows.
                cost_axis.plot([], [])
                continue
            cost_axis.errorbar(
                sizes, cost[:, 0], yerr=np.nan_to_num(cost[:, 1]), **style
            )
            for rows, (mean_cost, _), cell in zip(
                sizes, cost, (cells[rows] for rows in sizes)
            ):
                cost_axis.annotate(
                    f"{cell['reached']}/10",
                    (rows, mean_cost),
                    textcoords="offset points",
                    xytext=(4, 5),
                    fontsize=7,
                )
        cost_axis.set_xscale("log")
        cost_axis.set_yscale("log")
        cost_axis.margins(y=0.15)
        cost_axis.set_ylabel("Kernel evaluations to 95% test accuracy")
        cost_axis.set_title(f"{kernel_label} kernel")
        cost_axis.legend(fontsize=8)
        accuracy_axis.set_ylabel("Final test accuracy (%)")
        accuracy_axis.set_xlabel("Training rows M")
        accuracy_axis.set_xticks(sizes, [str(rows) for rows in sizes])
        accuracy_axis.xaxis.set_minor_formatter(NullFormatter())
        # Accuracy cannot exceed 100%; the upper error bars are cut there.
        accuracy_axis.set_ylim(top=101)
        accuracy_axis.legend(fontsize=8)
    figure.suptitle(
        "Added comparison, simulated, exact kernel values; mean ± std over seeds 0-9 "
        "(labels: seeds reaching 95%).\nPhotonic kernel = MerLin adaptation, not the "
        "paper's method. Dual and RBF are deterministic given the rows.",
        fontsize=9,
    )
    figure.tight_layout()
    figure.savefig(figure_path, dpi=150)
    plt.close(figure)


def main() -> None:
    """Parse the command line, write the table and the figure."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("output", type=Path, help="output path without extension")
    parser.add_argument(
        "--kernel",
        nargs=3,
        action="append",
        required=True,
        metavar=("LABEL", "PEGASOS_RUN", "DUAL_RUN"),
    )
    parser.add_argument("--classical", type=Path, required=True)
    arguments = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    kernels = [
        {
            "label": label,
            "pegasos": load_run(Path(pegasos_run)),
            "dual": load_run(Path(dual_run)),
        }
        for label, pegasos_run, dual_run in arguments.kernel
    ]
    classical = load_run(arguments.classical)
    report, series = build_report(kernels, classical)

    table_path = arguments.output.with_suffix(".md")
    figure_path = arguments.output.with_suffix(".png")
    table_path.write_text(report + "\n", encoding="utf-8")
    plot_report(series, figure_path)
    run_dirs = [classical["run_dir"]] + [
        kernel[role]["run_dir"] for kernel in kernels for role in ("pegasos", "dual")
    ]
    for run_dir in run_dirs:
        shutil.copy(table_path, run_dir / table_path.name)
        shutil.copy(figure_path, run_dir / figure_path.name)
    logger.info(report)
    logger.info("Wrote %s and %s", table_path, figure_path)


if __name__ == "__main__":
    main()
