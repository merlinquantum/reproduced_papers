"""Plot the figures of the reproduction from a finished run directory.

Usage (from ``papers/BP_identity_init``)::

    python utils/plot_results.py --run-dir outdir/run_YYYYMMDD-HHMMSS \
        --output-dir results --name fig1a

The plot type follows ``metrics.json``:

- ``gradient_variance`` with several qubit counts: variance of each reported
  parameter against the qubit count (Fig. 1 layout).
- ``gradient_variance`` with one qubit count: variance of every parameter
  against the layer index, one panel per arm (Fig. 3 layout).
- ``training``: evaluation curve (mean and standard deviation across trials)
  for every arm, and the gradient variance across trials against the training
  iteration (Figs. 2 and 4 layout).
- ``classical_baseline``: training accuracy against the iteration.
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from summarize_results import FIG1_PARAMETER, axis_value  # noqa: E402

logger = logging.getLogger(__name__)

SCOPE_LABEL = (
    "Reproduction: statevector simulation, 200 trials x 3 repetitions; "
    "paper points read from the published vector figures"
)


def plot_variance_against_qubits(
    metrics: dict, output_path: Path, paper: dict | None = None
) -> None:
    """Plot the reported-parameter variances against the qubit count.

    Parameters
    ----------
    metrics : dict
        Parsed ``metrics.json`` of a ``gradient_variance`` run.
    output_path : pathlib.Path
        Figure file to write.
    paper : dict | None
        Fig. 1 entry of ``paper_figure_data.json`` to overlay on the panel of
        the parameter the paper reports. Default value is None.
    """
    qubit_counts = metrics["qubit_counts"]
    first_arm = next(iter(metrics["arms"].values()))
    parameter_names = list(first_arm["reported_parameters"])
    figure, axes = plt.subplots(
        1, len(parameter_names), figsize=(4.2 * len(parameter_names), 3.6), sharey=True
    )
    axes = np.atleast_1d(axes)
    for axis, parameter_name in zip(axes, parameter_names):
        for arm_name, arm_metrics in metrics["arms"].items():
            by_count = arm_metrics["reported_parameters"][parameter_name][
                "variance_by_qubit_count"
            ]
            means = [by_count[str(count)]["mean"] for count in qubit_counts]
            spreads = [
                by_count[str(count)]["std_across_repetitions"] for count in qubit_counts
            ]
            axis.errorbar(
                qubit_counts, means, yerr=spreads, marker="o", capsize=3, label=arm_name
            )
        if paper is not None and parameter_name == FIG1_PARAMETER:
            for arm_name in metrics["arms"]:
                axis.plot(
                    paper["qubit_counts"],
                    [axis_value(y, paper["y_axis"]) for y in paper[f"{arm_name}_y"]],
                    linestyle="--",
                    marker="x",
                    color="black",
                    linewidth=0.8,
                    label=f"paper, {arm_name}",
                )
            axis.legend(fontsize=7)
        axis.set_yscale("log")
        axis.set_xlabel("number of qubits")
        axis.set_title(parameter_name)
    axes[0].set_ylabel("gradient variance across trials")
    axes[0].legend()
    figure.suptitle(SCOPE_LABEL, fontsize=7, y=0.995)
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def plot_variance_against_layers(
    metrics: dict, run_dir: Path, output_path: Path
) -> None:
    """Plot the variance of every parameter against the layer index.

    Parameters
    ----------
    metrics : dict
        Parsed ``metrics.json`` of a single-size ``gradient_variance`` run.
    run_dir : pathlib.Path
        Run directory holding the variance maps.
    output_path : pathlib.Path
        Figure file to write.
    """
    num_qubits = metrics["qubit_counts"][0]
    maps = np.load(run_dir / metrics["variance_maps_path"])
    arm_names = list(metrics["arms"])
    figure, axes = plt.subplots(
        1, len(arm_names), figsize=(5 * len(arm_names), 3.6), sharey=True
    )
    axes = np.atleast_1d(axes)
    for axis, arm_name in zip(axes, arm_names):
        mean_map = np.mean(
            [
                maps[f"{arm_name}/n{num_qubits}/rep{repetition}"]
                for repetition in range(metrics["repetitions"])
            ],
            axis=0,
        )
        for qubit in range(mean_map.shape[1]):
            axis.plot(mean_map[:, qubit], linewidth=0.9, label=f"qubit {qubit}")
        axis.set_xlabel("layer")
        axis.set_title(arm_name)
    axes[0].set_ylabel("gradient variance across trials")
    axes[0].legend(fontsize=7, ncol=2)
    figure.suptitle(SCOPE_LABEL, fontsize=7, y=0.995)
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def plot_training(
    metrics: dict, run_dir: Path, output_path: Path, paper: dict | None = None
) -> None:
    """Plot evaluation curves per arm and the gradient variance during training.

    Parameters
    ----------
    metrics : dict
        Parsed ``metrics.json`` of a ``training`` run.
    run_dir : pathlib.Path
        Run directory holding the training curves.
    output_path : pathlib.Path
        Figure file to write.
    """
    curves = np.load(run_dir / metrics["training_curves_path"])
    is_energy = metrics["objective"] == "energy"
    primary_key = "eval_energy" if is_energy else "eval_accuracy"
    figure, (curve_axis, variance_axis) = plt.subplots(1, 2, figsize=(11, 3.8))
    for arm_name in metrics["arms"]:
        # Repetition 0 is drawn; the other repetitions are summarized in
        # metrics.json.
        iterations = curves[f"{arm_name}/rep0/eval_iterations"]
        values = curves[f"{arm_name}/rep0/{primary_key}"]
        curve_axis.errorbar(
            iterations,
            values.mean(axis=1),
            yerr=values.std(axis=1, ddof=1),
            marker="o",
            markersize=3,
            capsize=2,
            label=arm_name,
        )
    if paper is not None:
        for arm_name in metrics["arms"]:
            if f"{arm_name}_y" in paper:
                curve_axis.plot(
                    paper["iterations"],
                    [axis_value(y, paper["y_axis"]) for y in paper[f"{arm_name}_y"]],
                    linestyle="--",
                    marker="x",
                    markersize=3,
                    color="black",
                    linewidth=0.8,
                    label=f"paper, {arm_name}",
                )
    if is_energy:
        curve_axis.axhline(
            metrics["exact_ground_energy"], color="green", linestyle="--", label="E min"
        )
    curve_axis.set_xlabel("training iteration")
    curve_axis.set_ylabel("energy" if is_energy else "training accuracy")
    curve_axis.legend()

    first_arm = next(iter(metrics["arms"]))
    variance_key = "gradient_variance" if is_energy else "expectation_gradient_variance"
    variance = curves[f"{first_arm}/rep0/{variance_key}"]
    if variance.ndim == 2:
        # Photonic adaptation: one column per phase; show the phases whose cell
        # touches modes 0-5 (the counterpart of the first three qubits).
        shown = curves["layout/modes"] <= 4
        lines = variance[:, shown]
    else:
        # Fig. 2(b) shows the parameters of the first three qubits; Fig. 4(b)
        # shows all parameters.
        shown_qubits = variance.shape[2] if is_energy else min(3, variance.shape[2])
        lines = variance[:, :, :shown_qubits].reshape(variance.shape[0], -1)
    variance_axis.plot(lines, linewidth=0.4, alpha=0.6)
    variance_axis.set_xlabel("training iteration")
    variance_axis.set_ylabel(f"gradient variance across trials ({first_arm})")
    figure.suptitle(SCOPE_LABEL, fontsize=7, y=0.995)
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def plot_classical(metrics: dict, output_path: Path) -> None:
    """Plot the logistic-regression training accuracy against the iteration.

    Parameters
    ----------
    metrics : dict
        Parsed ``metrics.json`` of a ``classical_baseline`` run.
    output_path : pathlib.Path
        Figure file to write.
    """
    figure, axis = plt.subplots(figsize=(5, 3.6))
    for entry in metrics["matched_protocol"]["repetitions"]:
        axis.errorbar(
            entry["eval_iterations"],
            entry["accuracy_mean"],
            yerr=entry["accuracy_std"],
            marker="o",
            markersize=3,
            capsize=2,
            label=f"repetition {entry['repetition']}",
        )
    axis.axhline(
        metrics["converged"]["train_accuracy"],
        color="gray",
        linestyle="--",
        label="converged full-batch fit",
    )
    axis.set_xlabel("training iteration")
    axis.set_ylabel("training accuracy (logistic regression)")
    axis.legend()
    figure.suptitle(SCOPE_LABEL, fontsize=7, y=0.995)
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def main(argv: list[str] | None = None) -> int:
    """Write the figure that matches the experiment of a run directory."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--name", required=True, help="Output file stem.")
    parser.add_argument(
        "--paper-key",
        default=None,
        help="Entry of <output-dir>/paper_figure_data.json to overlay (e.g. fig1a).",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    metrics = json.loads((args.run_dir / "metrics.json").read_text(encoding="utf-8"))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_path = args.output_dir / f"{args.name}.png"
    paper = None
    if args.paper_key is not None:
        paper_data = json.loads(
            (args.output_dir / "paper_figure_data.json").read_text(encoding="utf-8")
        )
        paper = paper_data[args.paper_key]
    experiment = metrics["experiment"]
    if experiment == "gradient_variance":
        if len(metrics["qubit_counts"]) > 1:
            plot_variance_against_qubits(metrics, output_path, paper)
        else:
            plot_variance_against_layers(metrics, args.run_dir, output_path)
    elif experiment in ("training", "merlin_training"):
        plot_training(metrics, args.run_dir, output_path, paper)
    elif experiment == "classical_baseline":
        plot_classical(metrics, output_path)
    else:
        raise ValueError(f"No plot is defined for experiment '{experiment}'.")
    # Keep a copy next to the structured artifacts the figure was drawn from.
    shutil.copyfile(output_path, args.run_dir / output_path.name)
    logger.info("Wrote %s and %s", output_path, args.run_dir / output_path.name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
