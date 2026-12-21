#!/usr/bin/env python3
"""Tabulate and plot the shift-rule extension (not in the reproduced paper).

Usage, from the paper folder::

    python utils/plot_shift_rule.py \
        --gradient-error-run outdir/run_YYYYMMDD-HHMMSS \
        --drifting-run outdir/run_YYYYMMDD-HHMMSS \
        --output-stem results/shift_rule_extension

Reads ``metrics.json`` and ``config_snapshot.json`` of a
``shift_rule_gradient_error_merlin`` run and of a
``drifting_7q_shift_rule_merlin`` run. Writes ``<stem>.png`` and
``<stem>_gradient_error.md`` to the given location and to the gradient-error
run directory.
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SCOPE_LABEL = "Extension (not in the paper), MerLin adaptation, simulated"
ESTIMATOR_STYLES = {
    "photonic_shift_general": ("Shift rule, 4 shifts per pair", "tab:blue", "o"),
    "photonic_shift_reduced": ("Shift rule, 2 shifts per pair", "tab:cyan", "s"),
    "finite_difference_0.1": (
        "Finite difference, half-width 0.1 (SPSA)",
        "tab:red",
        "^",
    ),
    "finite_difference_0.01": ("Finite difference, half-width 0.01", "tab:gray", "v"),
}
DRIFTING_VARIANTS = {
    "spsa_value_shots_{shots}": ("SPSA", "tab:red", "^"),
    "shift_general_value_shots_{shots}_equal_budget": (
        "Shift rule, 4 shifts per pair",
        "tab:blue",
        "o",
    ),
    "shift_reduced_value_shots_{shots}_equal_budget": (
        "Shift rule, 2 shifts per pair",
        "tab:cyan",
        "s",
    ),
}


def mean_and_std(per_seed: list[dict], metric: str) -> tuple[float, float]:
    """Return the mean and sample standard deviation of a metric over seeds.

    Parameters
    ----------
    per_seed : list[dict]
        Per-seed metrics of one variant.
    metric : str
        Metric name; every seed must report it.

    Returns
    -------
    tuple of (float, float)
        Mean and sample standard deviation.
    """
    values = [float(seed_metrics[metric]) for seed_metrics in per_seed]
    return statistics.fmean(values), statistics.stdev(values)


def gradient_error_table(metrics: dict, config: dict) -> str:
    """Render the gradient-error results as Markdown, one table per variant.

    Parameters
    ----------
    metrics : dict
        Parsed ``metrics.json`` of the gradient-error run.
    config : dict
        Parsed ``config_snapshot.json`` of the same run.

    Returns
    -------
    str
        Markdown text. Error cells read ``mean ± standard deviation`` over
        seeds; the ratio column divides the SPSA-step error by the error of
        the 4-shift rule, per seed.
    """
    budgets = config["gradient_error"]["total_shots"]
    lines = [
        f"Experiment: {metrics['experiment']} ({SCOPE_LABEL})",
        "",
        f"Seeds: {metrics['seeds']}. Root-mean-square error of dK/dtheta of "
        "single kernel entries at equal total shots; cells are mean ± sample "
        "standard deviation over seeds.",
    ]
    for variant_name, variant in metrics["variants"].items():
        per_seed = variant["per_seed"]
        exact_mean, exact_std = mean_and_std(per_seed, "rms_exact_derivative")
        disagreement = max(
            seed_metrics["max_rule_disagreement"] for seed_metrics in per_seed
        )
        lines += [
            "",
            f"Variant {variant_name}: root-mean-square exact derivative "
            f"{exact_mean:.4f} ± {exact_std:.4f}; largest difference between "
            f"the exact derivatives of the two rules {disagreement:.1e}.",
            "",
            "| Total shots | "
            + " | ".join(style[0] for style in ESTIMATOR_STYLES.values())
            + " | Error ratio, SPSA step / 4-shift rule |",
            "|---:|" + "---:|" * (len(ESTIMATOR_STYLES) + 1),
        ]
        for budget in budgets:
            cells = []
            for estimator in ESTIMATOR_STYLES:
                mean, std = mean_and_std(
                    per_seed, f"rms_error_{estimator}_shots_{budget}"
                )
                cells.append(f"{mean:.4f} ± {std:.4f}")
            ratios = [
                seed_metrics[f"rms_error_finite_difference_0.1_shots_{budget}"]
                / seed_metrics[f"rms_error_photonic_shift_general_shots_{budget}"]
                for seed_metrics in per_seed
            ]
            cells.append(
                f"{statistics.fmean(ratios):.2f} ± {statistics.stdev(ratios):.2f}"
            )
            lines.append(f"| {budget} | " + " | ".join(cells) + " |")
        for half_width in config["gradient_error"]["finite_difference_half_widths"]:
            mean, std = mean_and_std(
                per_seed, f"rms_bias_finite_difference_{half_width}"
            )
            lines.append("")
            lines.append(
                f"Root-mean-square bias of the finite difference of half-width "
                f"{half_width}: {mean:.4f} ± {std:.4f}."
            )
    return "\n".join(lines) + "\n"


def plot_extension(
    gradient_metrics: dict, gradient_config: dict, drifting_metrics: dict
):
    """Draw gradient error against shots and drift tracking against shots.

    Parameters
    ----------
    gradient_metrics, gradient_config : dict
        ``metrics.json`` and ``config_snapshot.json`` of the gradient-error run.
    drifting_metrics : dict
        ``metrics.json`` of the drifting training run.

    Returns
    -------
    matplotlib.figure.Figure
        Figure with one panel per gradient-error variant and one tracking panel.
    """
    budgets = gradient_config["gradient_error"]["total_shots"]
    variants = gradient_metrics["variants"]
    figure, axes = plt.subplots(
        1, len(variants) + 1, figsize=(5.2 * (len(variants) + 1), 4.4)
    )
    for axis, (variant_name, variant) in zip(axes, variants.items(), strict=False):
        for estimator, (label, color, marker) in ESTIMATOR_STYLES.items():
            statistics_per_budget = [
                mean_and_std(
                    variant["per_seed"], f"rms_error_{estimator}_shots_{budget}"
                )
                for budget in budgets
            ]
            axis.errorbar(
                budgets,
                [mean for mean, _ in statistics_per_budget],
                yerr=[std for _, std in statistics_per_budget],
                label=label,
                color=color,
                marker=marker,
                capsize=3,
            )
        exact_mean, _ = mean_and_std(variant["per_seed"], "rms_exact_derivative")
        axis.axhline(exact_mean, color="black", linestyle=":", linewidth=1)
        axis.annotate(
            "size of the exact derivative",
            (budgets[-1], exact_mean),
            textcoords="offset points",
            xytext=(0, 4),
            ha="right",
            fontsize=8,
        )
        axis.set_xscale("log", base=2)
        axis.set_yscale("log")
        axis.set_xlabel("Total shots of one derivative estimate")
        axis.set_ylabel("Root-mean-square error of dK/dθ")
        axis.set_title(f"Gradient error, {variant_name.split('_')[1]} mode pairs")
        axis.grid(alpha=0.3, which="both")
    axes[0].legend(fontsize=8)

    tracking_axis = axes[-1]
    shot_counts = sorted(
        int(name.rsplit("_", 1)[1])
        for name in drifting_metrics["variants"]
        if name.startswith("spsa_value_shots_")
    )
    for offset, (pattern, (label, color, marker)) in zip(
        (-0.04, 0.0, 0.04), DRIFTING_VARIANTS.items(), strict=True
    ):
        statistics_per_count = [
            mean_and_std(
                drifting_metrics["variants"][pattern.format(shots=shots)]["per_seed"],
                "mean_tracking_error_mod_pi",
            )
            for shots in shot_counts
        ]
        tracking_axis.errorbar(
            [shots * 2**offset for shots in shot_counts],
            [mean for mean, _ in statistics_per_count],
            yerr=[std for _, std in statistics_per_count],
            label=label,
            color=color,
            marker=marker,
            capsize=3,
        )
    tracking_axis.set_xscale("log", base=2)
    tracking_axis.set_xlabel("Shots per kernel value (SPSA step = 2 values)")
    tracking_axis.set_ylabel("Mean tracking error of θ, modulo π (rad)")
    tracking_axis.set_title("Drift tracking (Fig. 4 settings), equal gradient shots")
    tracking_axis.grid(alpha=0.3, which="both")
    tracking_axis.legend(fontsize=8)
    figure.suptitle(
        f"{SCOPE_LABEL}; seeds {gradient_metrics['seeds'][0]} to "
        f"{gradient_metrics['seeds'][-1]}, bars: sample standard deviation",
        fontsize=10,
    )
    figure.tight_layout()
    return figure


def main() -> None:
    """Parse the command line and write the table and the figure."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gradient-error-run", type=Path, required=True)
    parser.add_argument("--drifting-run", type=Path, required=True)
    parser.add_argument("--output-stem", type=Path, required=True)
    arguments = parser.parse_args()

    def load(run_dir: Path, name: str) -> dict:
        return json.loads((run_dir / name).read_text(encoding="utf-8"))

    gradient_metrics = load(arguments.gradient_error_run, "metrics.json")
    gradient_config = load(arguments.gradient_error_run, "config_snapshot.json")
    drifting_metrics = load(arguments.drifting_run, "metrics.json")

    table = gradient_error_table(gradient_metrics, gradient_config)
    figure = plot_extension(gradient_metrics, gradient_config, drifting_metrics)
    stem = arguments.output_stem
    stem.parent.mkdir(parents=True, exist_ok=True)
    for directory in (stem.parent, arguments.gradient_error_run):
        (directory / f"{stem.name}_gradient_error.md").write_text(
            table, encoding="utf-8"
        )
        figure.savefig(directory / f"{stem.name}.png", dpi=150)
    print(table)


if __name__ == "__main__":
    main()
