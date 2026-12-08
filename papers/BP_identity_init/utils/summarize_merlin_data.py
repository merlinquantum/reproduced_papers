"""Tables and figure for the MerLin adaptations that use MNIST inputs.

Covers the photonic counterparts of Fig. 1(b) (gradient at initialization with
image inputs) and of Fig. 2 (even/odd classifier), added by the amendment to
the Phase 4 adaptation plan.

Usage (from ``papers/BP_identity_init``)::

    python utils/summarize_merlin_data.py \
        --image-runs outdir/merlin/fig1b_unbunched/run_A outdir/merlin/fig1b_fock/run_B \
        --training-run outdir/merlin/fig2_merged --classical-run outdir/merlin/fig2_classical/run_C \
        --qubit-training-run outdir/fig2_merged --output-dir results

Writes ``results/merlin_data_summary.md``, ``results/merlin_data_summary.json``
and ``results/fig1b_merlin_adaptation.png``. ``--training-run`` and the two
runs that go with it may be omitted to summarize the image-gradient runs only.
Every number is computed here from the structured artifacts, and the criteria
are the ones fixed before the runs.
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

logger = logging.getLogger(__name__)

RANDOM_SLOPE_THRESHOLD = -0.10
SIGMA_FACTOR = 3.0
LATE_UPDATES = 50
HARDWARE_FIELDS = (
    ("computation_space", "Computation space"),
    ("detector_model", "Detector model"),
    ("photon_number", "Photon number"),
    ("number_of_modes", "Number of modes"),
    ("input_state", "Input state"),
    ("encoding", "Encoding"),
    ("measurement_strategy", "Measurement strategy"),
    ("postselection", "Postselection"),
    ("simulator_or_qpu", "Simulator / QPU"),
    ("shot_count", "Shot count"),
    ("wall_clock_seconds", "Wall-clock time (s)"),
    ("seeds", "Seeds"),
)


def markdown_table(headers: list[str], rows: list[list[str]]) -> str:
    """Render a GitHub-flavored Markdown table."""
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines)


def load_metrics(run_dir: Path) -> dict:
    """Read ``metrics.json`` of a run directory."""
    return json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))


def summarize_image_gradient_run(run_dir: Path) -> tuple[dict, list[str]]:
    """Summarize one photonic Fig. 1(b) run against its criteria.

    Parameters
    ----------
    run_dir : pathlib.Path
        ``merlin_gradient_variance`` run with ``input = "mnist_amplitude"``.

    Returns
    -------
    tuple[dict, list[str]]
        Structured summary and Markdown sections.
    """
    metrics = load_metrics(run_dir)
    if metrics["input"] != "mnist_amplitude":
        raise ValueError(f"{run_dir}: not an image-input run.")
    maps = np.load(run_dir / metrics["gradient_maps_path"])
    mode_counts = metrics["mode_counts"]
    largest = str(max(mode_counts))
    rows = []
    per_size: dict[str, dict] = {}
    for count in mode_counts:
        row = [str(count), str(count // 2)]
        per_size[str(count)] = {}
        for arm in ("identity_block", "random"):
            reported = metrics["arms"][arm]["reported_by_mode_count"][str(count)]
            mean_map = np.mean(
                [
                    maps[f"{arm}/m{count}/rep{repetition}/mean_square"]
                    for repetition in range(metrics["repetitions"])
                ],
                axis=0,
            )
            per_size[str(count)][arm] = {
                "reported_gate": reported["mean_square"],
                "reported_gate_std_across_repetitions": reported[
                    "mean_square_std_across_repetitions"
                ],
                "map_median": float(np.median(mean_map)),
                "map_max": float(mean_map.max()),
                "fraction_nonzero": float((mean_map > 1e-20).mean()),
            }
            row += [
                f"{reported['mean_square']:.2e}",
                f"{reported['mean_square_std_across_repetitions']:.1e}",
                f"{np.median(mean_map):.2e}",
                f"{mean_map.max():.2e}",
            ]
        rows.append(row)
    random_slope = metrics["arms"]["random"]["ln_slope_per_mode"]
    identity_value = per_size[largest]["identity_block"]["reported_gate"]
    random_value = per_size[largest]["random"]["reported_gate"]
    criteria = {
        "random_ln_slope_per_mode": random_slope,
        "criterion_random_slope_met": random_slope is not None
        and random_slope < RANDOM_SLOPE_THRESHOLD,
        "identity_reported_gate_at_largest_size": identity_value,
        "random_reported_gate_at_largest_size": random_value,
        "criterion_identity_above_random_met": identity_value > random_value,
    }
    space = metrics["computation_space"]
    sections = [
        f"## Fig. 1(b) counterpart, {space.upper()} detection (`{run_dir.as_posix()}`)",
        markdown_table(
            [
                "modes",
                "photons",
                "identity: reported gate",
                "sd(rep)",
                "identity: map median",
                "identity: map max",
                "random: reported gate",
                "sd(rep)",
                "random: map median",
                "random: map max",
            ],
            rows,
        ),
        "Pre-declared criteria: random ln-slope < "
        f"{RANDOM_SLOPE_THRESHOLD} per mode: slope {random_slope:.3f}, "
        f"{'met' if criteria['criterion_random_slope_met'] else 'not met'}; "
        f"identity-block value above the random one at {largest} modes: "
        f"{identity_value:.2e} against {random_value:.2e}, "
        f"{'met' if criteria['criterion_identity_above_random_met'] else 'NOT met'}.",
    ]
    hardware = metrics["hardware"]
    hardware_rows = []
    for field, label in HARDWARE_FIELDS:
        values = [hardware[str(count)][field] for count in mode_counts]
        if field == "wall_clock_seconds":
            cell = ", ".join(
                f"m={count}: {value:.0f}" for count, value in zip(mode_counts, values)
            )
        elif field in ("photon_number", "number_of_modes"):
            cell = ", ".join(str(value) for value in values)
        elif field in ("input_state", "encoding"):
            cell = f"{values[-1]} (at {largest} modes)"
        else:
            cell = str(values[0])
        hardware_rows.append([label, cell])
    sections.append(markdown_table(["Field", "Value"], hardware_rows))
    summary = {
        "run": run_dir.as_posix(),
        "criteria": criteria,
        "by_mode_count": per_size,
        "hardware": hardware,
    }
    return summary, sections


def summarize_training_run(
    run_dir: Path, classical_dir: Path, qubit_dir: Path
) -> tuple[dict, list[str]]:
    """Summarize the photonic classifier against its criteria.

    Parameters
    ----------
    run_dir : pathlib.Path
        ``merlin_training`` run (single run or merged shards).
    classical_dir : pathlib.Path
        ``classical_baseline`` run on the same images.
    qubit_dir : pathlib.Path
        Phase 3 qubit classifier run (merged), for reference values.

    Returns
    -------
    tuple[dict, list[str]]
        Structured summary and Markdown sections.
    """
    metrics = load_metrics(run_dir)
    classical = load_metrics(classical_dir)
    qubit = load_metrics(qubit_dir)
    curves = np.load(run_dir / metrics["training_curves_path"])
    arm_names = list(metrics["arms"])
    repetitions = range(metrics["repetitions"])

    iterations = [
        point["iteration"]
        for point in metrics["arms"][arm_names[0]]["repetitions"][0]["evaluations"]
    ]
    curve_rows = []
    curve_data: dict[str, list[dict]] = {arm: [] for arm in arm_names}
    for index, iteration in enumerate(iterations):
        row = [str(iteration)]
        for arm in arm_names:
            means = [
                metrics["arms"][arm]["repetitions"][repetition]["evaluations"][index][
                    "accuracy"
                ]["mean"]
                for repetition in repetitions
            ]
            trial_stds = [
                metrics["arms"][arm]["repetitions"][repetition]["evaluations"][index][
                    "accuracy"
                ]["std"]
                for repetition in repetitions
            ]
            curve_data[arm].append(
                {
                    "iteration": iteration,
                    "mean": float(np.mean(means)),
                    "std_across_repetitions": float(np.std(means)),
                    "std_across_trials": float(np.mean(trial_stds)),
                }
            )
            row.append(f"{np.mean(means):.4f} ({np.std(means):.4f})")
        curve_rows.append(row)

    final = {
        arm: {
            "mean": metrics["arms"][arm]["final_accuracy_mean"],
            "std_across_repetitions": metrics["arms"][arm][
                "final_accuracy_std_across_repetitions"
            ],
        }
        for arm in arm_names
    }
    spread = max(
        final["identity_block"]["std_across_repetitions"],
        final["zeros"]["std_across_repetitions"],
        final["random"]["std_across_repetitions"],
    )
    identity_minus_zeros = final["identity_block"]["mean"] - final["zeros"]["mean"]
    random_minus_identity = final["random"]["mean"] - final["identity_block"]["mean"]

    # Phases whose cell touches modes 0-5: cells with upper mode 0..4.
    shown = curves["layout/modes"] <= 4
    late_identity = np.mean(
        [
            curves[f"identity_block/rep{repetition}/expectation_gradient_variance"][
                -LATE_UPDATES:
            ].mean(axis=0)[shown]
            for repetition in repetitions
        ],
        axis=0,
    )
    first_random = np.mean(
        [
            curves[f"random/rep{repetition}/expectation_gradient_variance"][0][shown]
            for repetition in repetitions
        ],
        axis=0,
    )
    first_identity = np.mean(
        [
            curves[f"identity_block/rep{repetition}/expectation_gradient_variance"][0][
                shown
            ]
            for repetition in repetitions
        ],
        axis=0,
    )
    criteria = {
        "largest_std_across_repetitions": spread,
        "identity_minus_zeros": identity_minus_zeros,
        "criterion_identity_beats_zeros_met": identity_minus_zeros
        > SIGMA_FACTOR * spread,
        "random_minus_identity": random_minus_identity,
        "criterion_random_not_below_identity_met": random_minus_identity
        > -SIGMA_FACTOR * spread,
        "identity_late_median_variance": float(np.median(late_identity)),
        "random_first_update_median_variance": float(np.median(first_random)),
        "identity_first_update_median_variance": float(np.median(first_identity)),
        "criterion_variance_above_random_level_met": float(np.median(late_identity))
        > float(np.median(first_random)),
    }
    qubit_final = {
        arm: qubit["arms"][arm]["final_accuracy_mean"] for arm in qubit["arms"]
    }
    classical_summary = {
        "matched_protocol_final_accuracy_mean": classical["matched_protocol"][
            "final_accuracy_mean"
        ],
        "matched_protocol_final_accuracy_std_across_repetitions": classical[
            "matched_protocol"
        ]["final_accuracy_std_across_repetitions"],
        "converged_train_accuracy": classical["converged"]["train_accuracy"],
        "num_features": classical["num_features"],
    }
    hardware = metrics["hardware"]
    sections = [
        f"## Fig. 2 counterpart: photonic even/odd classifier (`{run_dir.as_posix()}`)",
        "Training accuracy on the 700 images, mean over 3 repetitions of the "
        "200-trial mean (standard deviation across repetitions in brackets).",
        markdown_table(["iteration", *arm_names], curve_rows),
        "Final accuracy (iteration "
        f"{iterations[-1]}): "
        + "; ".join(
            f"{arm} {values['mean']:.4f} (sd(rep) {values['std_across_repetitions']:.4f})"
            for arm, values in final.items()
        )
        + ". Qubit classifier of Phase 3 (10 qubits, 32x32 images) for reference: "
        + "; ".join(f"{arm} {value:.4f}" for arm, value in qubit_final.items())
        + ".",
        "Classical context on the same images "
        f"({classical_summary['num_features']} features): logistic regression "
        f"{classical_summary['matched_protocol_final_accuracy_mean']:.4f} (sd(rep) "
        f"{classical_summary['matched_protocol_final_accuracy_std_across_repetitions']:.4f}) "
        "under the same protocol; "
        f"{classical_summary['converged_train_accuracy']:.4f} for a converged "
        "full-batch fit.",
        "Pre-declared criteria (largest sd across repetitions "
        f"{spread:.4f}): identity blocks beat zeros by more than 3 sd: difference "
        f"{identity_minus_zeros:+.4f}, "
        f"{'met' if criteria['criterion_identity_beats_zeros_met'] else 'NOT met'}; "
        "random not below identity blocks by more than 3 sd: difference "
        f"{random_minus_identity:+.4f}, "
        f"{'met' if criteria['criterion_random_not_below_identity_met'] else 'NOT met'}; "
        "median variance of dE/dphase over the phases on modes 0-5, identity blocks "
        f"in the last {LATE_UPDATES} updates {criteria['identity_late_median_variance']:.2e} "
        "against random initialization at update 1 "
        f"{criteria['random_first_update_median_variance']:.2e}: "
        f"{'met' if criteria['criterion_variance_above_random_level_met'] else 'NOT met'} "
        "(identity blocks at update 1: "
        f"{criteria['identity_first_update_median_variance']:.2e}).",
        markdown_table(
            ["Field", "Value"],
            [
                [
                    label,
                    f"{metrics['wall_clock_seconds']:.0f} (sum over the merged runs)"
                    if field == "wall_clock_seconds"
                    else str(hardware[field]),
                ]
                for field, label in HARDWARE_FIELDS
            ]
            + [["Gradients", str(hardware["gradients"])]],
        ),
    ]
    summary = {
        "run": run_dir.as_posix(),
        "criteria": criteria,
        "final_accuracy": final,
        "accuracy_curves": curve_data,
        "qubit_reference_final_accuracy": qubit_final,
        "classical_context": classical_summary,
        "hardware": hardware,
    }
    return summary, sections


def plot_image_gradients(run_dirs: list[Path], output_path: Path) -> None:
    """Plot reported-gate, map-maximum and map-median values against size.

    Parameters
    ----------
    run_dirs : list[pathlib.Path]
        Photonic Fig. 1(b) runs, one panel each.
    output_path : pathlib.Path
        Figure file to write.
    """
    figure, axes = plt.subplots(1, len(run_dirs), figsize=(5.4 * len(run_dirs), 3.8))
    axes = np.atleast_1d(axes)
    for axis, run_dir in zip(axes, run_dirs):
        metrics = load_metrics(run_dir)
        maps = np.load(run_dir / metrics["gradient_maps_path"])
        mode_counts = metrics["mode_counts"]
        for arm, marker in (("identity_block", "o"), ("random", "s")):
            mean_maps = [
                np.mean(
                    [
                        maps[f"{arm}/m{count}/rep{repetition}/mean_square"]
                        for repetition in range(metrics["repetitions"])
                    ],
                    axis=0,
                )
                for count in mode_counts
            ]
            axis.plot(
                mode_counts,
                [mean_map.max() for mean_map in mean_maps],
                marker=marker,
                label=f"{arm}, largest over all phases",
            )
            axis.plot(
                mode_counts,
                [np.median(mean_map) for mean_map in mean_maps],
                marker=marker,
                markersize=3,
                linestyle=":",
                label=f"{arm}, median over all phases",
            )
        axis.set_yscale("log")
        axis.set_xlabel("number of modes (photons = modes / 2)")
        axis.set_title(
            f"{metrics['computation_space'].upper()} detection, MNIST inputs"
        )
        axis.legend(fontsize=7)
    axes[0].set_ylabel("mean squared gradient across trials")
    figure.suptitle(
        "MerLin photonic adaptation (not the paper's experiment): simulator, "
        "reduced-scope validation, 200 trials x 3 repetitions",
        fontsize=7,
        y=0.995,
    )
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)
    for run_dir in run_dirs:
        shutil.copyfile(output_path, run_dir / output_path.name)


def main(argv: list[str] | None = None) -> int:
    """Write the summary of the MNIST-input MerLin adaptations."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--image-runs", type=Path, nargs="+", required=True)
    parser.add_argument("--training-run", type=Path, default=None)
    parser.add_argument("--classical-run", type=Path, default=None)
    parser.add_argument("--qubit-training-run", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    summary: dict = {"image_gradient_runs": {}}
    sections = [
        "# MerLin photonic adaptations with MNIST inputs (generated by `utils/summarize_merlin_data.py`)",
        "These are adaptations, not the paper's experiments. Images are "
        "amplitude-encoded on the collision-free states of m modes and m/2 photons "
        "(assumed prepared). Values are means over 3 repetitions of a 200-trial "
        "statistic; `sd(rep)` is the standard deviation across repetitions. The "
        "reported gate is the last beam splitter on modes (0, 1). Scope: "
        "reduced-scope validation on a simulator.",
    ]
    for run_dir in args.image_runs:
        run_summary, run_sections = summarize_image_gradient_run(run_dir)
        space = load_metrics(run_dir)["computation_space"]
        summary["image_gradient_runs"][space] = run_summary
        sections += run_sections
    if args.training_run is not None:
        if args.classical_run is None or args.qubit_training_run is None:
            parser.error(
                "--training-run needs --classical-run and --qubit-training-run"
            )
        training_summary, training_sections = summarize_training_run(
            args.training_run, args.classical_run, args.qubit_training_run
        )
        summary["training"] = training_summary
        sections += training_sections

    args.output_dir.mkdir(parents=True, exist_ok=True)
    figure_path = args.output_dir / "fig1b_merlin_adaptation.png"
    plot_image_gradients(args.image_runs, figure_path)
    (args.output_dir / "merlin_data_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    (args.output_dir / "merlin_data_summary.md").write_text(
        "\n\n".join(sections) + "\n", encoding="utf-8"
    )
    logger.info(
        "Wrote merlin_data_summary.md, merlin_data_summary.json and %s", figure_path
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
