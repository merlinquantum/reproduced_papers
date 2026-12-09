"""Phase 5 comparison tables: initializations compared under matched conditions.

Usage (from ``papers/BP_identity_init``)::

    python utils/compare_fair.py \
        --fig1a RUN --fig1b RUN --fig3 RUN --fig4 RUN --fig2 MERGED \
        --classical RUN --merlin-fig2 MERGED --merlin-classical RUN \
        [--scaling MERGED_10Q MERGED_12Q] \
        [--merlin-scaling MERGED_10M MERGED_12M] \
        [--merlin-vqe MERGED_8M ... MERGED_20M] --output-dir results

Reads the structured artifacts of the reproduction (Phase 3), the MerLin
adaptation (Phase 4) and, when given, the Phase 5 scaling extensions, applies
the decision rules fixed before the comparison and writes
``results/comparison.md``, ``results/comparison.json`` and
``results/comparison_training.png``. Nothing is ranked by hand.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from summarize_results import FIG1_PARAMETER, axis_value  # noqa: E402

logger = logging.getLogger(__name__)

# Fixed before the comparison tables were generated.
TIE_SIGMA_FACTOR = 3.0
FLAT_SLOPE_TOLERANCE = 0.05
DECAY_SLOPE_THRESHOLD = -0.10
EXPECTED_REPETITIONS = 3
ARM_ROLES = {
    "identity_block": "method (identity-block initialization)",
    "zeros": "paper baseline (all-zero initialization)",
    "random": "additional baseline (random initialization)",
}


def load_json(path: Path) -> dict:
    """Read a JSON file."""
    return json.loads(path.read_text(encoding="utf-8"))


def source_config(run_dir: Path) -> dict:
    """Return the configuration of a run, or of the first shard of a merge."""
    snapshot = run_dir / "config_snapshot.json"
    if snapshot.is_file():
        return load_json(snapshot)
    manifest = load_json(run_dir / "merge_manifest.json")
    return load_json(Path(manifest["sources"][0]["run_dir"]) / "config_snapshot.json")


def wall_clock_by_arm(run_dir: Path, metrics: dict) -> dict[str, str]:
    """Describe the wall-clock time behind each arm of a training run."""
    manifest_path = run_dir / "merge_manifest.json"
    arm_names = list(metrics["arms"])
    if not manifest_path.is_file():
        total = metrics["wall_clock_seconds"]
        return {
            arm: f"{total / 60:.1f} min for all {len(arm_names)} arms x "
            f"{metrics['repetitions']} repetitions (one run)"
            for arm in arm_names
        }
    times: dict[str, list[float]] = {arm: [] for arm in arm_names}
    for source in load_json(manifest_path)["sources"]:
        shard_metrics = load_json(Path(source["run_dir"]) / "metrics.json")
        times[source["arm"]].append(shard_metrics["wall_clock_seconds"] / 60)
    return {
        arm: f"{min(values):.1f} to {max(values):.1f} min per repetition"
        for arm, values in times.items()
    }


def training_comparison(
    run_dir: Path, value_key: str, direction: str, label: str, scope: str, machine: str
) -> dict:
    """Compare the arms of one training experiment under the frozen rule.

    Parameters
    ----------
    run_dir : pathlib.Path
        Training run (single run or merged shards).
    value_key : str
        ``"energy"`` or ``"accuracy"``.
    direction : str
        ``"minimize"`` or ``"maximize"``.
    label : str
        Name of the experiment in the tables.
    scope : str
        Result-scope label.
    machine : str
        Where the runs were executed.

    Returns
    -------
    dict
        Rows per arm and the pairwise verdicts of identity blocks against the
        other arms.

    Raises
    ------
    ValueError
        If an arm misses a repetition or holds a non-finite value.
    """
    metrics = load_json(run_dir / "metrics.json")
    config = source_config(run_dir)
    circuit = config.get("circuit", {})
    photonic = config.get("photonic")
    if metrics["experiment"] in ("merlin_training", "merlin_vqe"):
        columns = 2 * photonic["num_blocks"] * photonic["block_depth"]
        resources = (
            f"{photonic['num_modes']} modes, {photonic['num_modes'] // 2} photons, "
            f"{columns} mesh columns"
        )
    else:
        num_parameters = (
            2 * circuit["num_blocks"] * circuit["block_depth"] * circuit["num_qubits"]
        )
        resources = f"{circuit['num_qubits']} qubits, {num_parameters} parameters"
    timing = wall_clock_by_arm(run_dir, metrics)
    rows = {}
    for arm, arm_metrics in metrics["arms"].items():
        finals = arm_metrics[f"final_{value_key}_mean_per_repetition"]
        if len(finals) != EXPECTED_REPETITIONS or not np.all(np.isfinite(finals)):
            raise ValueError(f"{run_dir}: arm {arm} has invalid repetitions {finals}.")
        trial_spread = float(
            np.mean(
                [
                    entry["evaluations"][-1][value_key]["std"]
                    for entry in arm_metrics["repetitions"]
                ]
            )
        )
        rows[arm] = {
            "role": ARM_ROLES[arm],
            "provenance": f"locally executed ({machine})",
            "scope": scope,
            "successful_runs": len(finals),
            "expected_runs": EXPECTED_REPETITIONS,
            "metric": float(np.mean(finals)),
            "sd_rep": float(np.std(finals)),
            "sd_trials": trial_spread,
            "resources": resources,
            "wall_clock": timing[arm],
        }
        if value_key == "energy":
            rows[arm]["gap_to_ground"] = (
                rows[arm]["metric"] - metrics["exact_ground_energy"]
            )

    sign = -1.0 if direction == "minimize" else 1.0
    pairwise = {}
    for other in ("zeros", "random"):
        difference = rows["identity_block"]["metric"] - rows[other]["metric"]
        tolerance = TIE_SIGMA_FACTOR * max(
            rows["identity_block"]["sd_rep"], rows[other]["sd_rep"]
        )
        if abs(difference) <= tolerance:
            verdict = "tied"
        elif sign * difference > 0:
            verdict = "identity_block better (separated)"
        else:
            verdict = f"{other} better (separated)"
        pairwise[f"identity_block_vs_{other}"] = {
            "difference": difference,
            "tie_tolerance": tolerance,
            "verdict": verdict,
        }
    return {
        "label": label,
        "run": run_dir.as_posix(),
        "metric": f"final mean {value_key}",
        "direction": direction,
        "trials": metrics["trials"],
        "iterations": metrics["iterations"],
        "exact_ground_energy": metrics.get("exact_ground_energy"),
        "rows": rows,
        "pairwise": pairwise,
    }


def gradient_comparison(run_dir: Path, label: str, flat_required: bool) -> dict:
    """Apply the frozen slope rule to a gradient-variance run."""
    metrics = load_json(run_dir / "metrics.json")
    slopes = {
        arm: metrics["arms"][arm]["reported_parameters"][FIG1_PARAMETER][
            "log_linear_slope_per_qubit"
        ]
        for arm in ("identity_block", "random")
    }
    identity_ok = (
        abs(slopes["identity_block"]) < FLAT_SLOPE_TOLERANCE
        if flat_required
        else slopes["identity_block"] > DECAY_SLOPE_THRESHOLD
    )
    random_ok = slopes["random"] < DECAY_SLOPE_THRESHOLD
    counts = metrics["qubit_counts"]
    largest = str(max(counts))
    values = {
        arm: metrics["arms"][arm]["reported_parameters"][FIG1_PARAMETER][
            "variance_by_qubit_count"
        ][largest]
        for arm in ("identity_block", "random")
    }
    return {
        "label": label,
        "run": run_dir.as_posix(),
        "ln_slope_per_qubit": slopes,
        "largest_size": int(largest),
        "variance_at_largest_size": {
            arm: {"mean": value["mean"], "sd_rep": value["std_across_repetitions"]}
            for arm, value in values.items()
        },
        "repetitions": metrics["repetitions"],
        "wall_clock_seconds": metrics["wall_clock_seconds"],
        "outcome": "SUPPORTED" if identity_ok and random_ok else "UNSUPPORTED",
    }


def table(headers: list[str], rows: list[list[str]]) -> str:
    """Render a GitHub-flavored Markdown table."""
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    return "\n".join(lines + ["| " + " | ".join(row) + " |" for row in rows])


def training_section(comparison: dict, extra_rows: list[list[str]]) -> list[str]:
    """Markdown for one training comparison."""
    rows = []
    for arm, row in comparison["rows"].items():
        metric = f"{row['metric']:.4f}"
        if "gap_to_ground" in row:
            metric += f" (gap {row['gap_to_ground']:.4f})"
        rows.append(
            [
                arm,
                row["role"],
                row["provenance"],
                row["scope"],
                f"{row['successful_runs']} / {row['expected_runs']}",
                metric,
                f"sd_rep {row['sd_rep']:.4f}; sd_trials {row['sd_trials']:.3f}",
                "same circuit, parameters, optimizer, budget, inputs; only the "
                "initial values differ",
                row["resources"],
                row["wall_clock"],
                "COMMENSURABLE",
            ]
        )
    rows += extra_rows
    sections = [
        f"## {comparison['label']}",
        f"Metric: {comparison['metric']} ({comparison['direction']}), "
        f"{comparison['trials']} trials, {comparison['iterations']} updates, mean over "
        "3 repetitions.",
        table(
            [
                "System",
                "Role",
                "Provenance",
                "Scope",
                "Successful / expected runs",
                "Metric",
                "Variability",
                "Matching basis",
                "Parameters or resources",
                "Wall-clock time",
                "Status",
            ],
            rows,
        ),
        "Pairwise, tie tolerance = 3 x the larger sd_rep: "
        + "; ".join(
            f"{name.replace('_', ' ')}: difference {entry['difference']:+.4f}, "
            f"tolerance {entry['tie_tolerance']:.4f}, {entry['verdict']}"
            for name, entry in comparison["pairwise"].items()
        )
        + ".",
    ]
    return sections


def main(argv: list[str] | None = None) -> int:
    """Write the Phase 5 comparison."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for name in ("fig1a", "fig1b", "fig3", "fig4", "fig2", "classical"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--merlin-fig2", type=Path, required=True)
    parser.add_argument("--merlin-classical", type=Path, required=True)
    parser.add_argument("--scaling", type=Path, nargs="*", default=[])
    parser.add_argument("--merlin-scaling", type=Path, nargs="*", default=[])
    parser.add_argument("--merlin-vqe", type=Path, nargs="*", default=[])
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    paper = load_json(args.output_dir / "paper_figure_data.json")

    summary: dict = {}
    sections = [
        "# Phase 5 comparison (generated by `utils/compare_fair.py`)",
        "The paper compares initializations of one circuit; it makes no claim "
        "against a classical model. `sd_rep` is the standard deviation of the "
        "per-repetition mean across 3 repetitions (seeds 1903, 2903, 3903); "
        "`sd_trials` the spread across the trials of a repetition. Two arms are "
        "tied when their difference is at most 3 x the larger `sd_rep`.",
    ]

    # Gradient claims: the paper's own baseline is the right control.
    gradient = {
        "C1": gradient_comparison(args.fig1a, "C1, Fig. 1(a): product input", True),
        "C2": gradient_comparison(args.fig1b, "C2, Fig. 1(b): MNIST input", False),
    }
    fig3_metrics = load_json(args.fig3 / "metrics.json")
    fig3_maps = np.load(args.fig3 / fig3_metrics["variance_maps_path"])
    size = fig3_metrics["qubit_counts"][0]
    mean_maps = {
        arm: np.mean(
            [
                fig3_maps[f"{arm}/n{size}/rep{repetition}"]
                for repetition in range(fig3_metrics["repetitions"])
            ],
            axis=0,
        )
        for arm in ("identity_block", "random")
    }
    fraction = float((mean_maps["identity_block"] > mean_maps["random"].max()).mean())
    gradient["C3"] = {
        "label": "C3, Fig. 3: 7-qubit VQE at initialization",
        "run": args.fig3.as_posix(),
        "fraction_identity_above_largest_random": fraction,
        "repetitions": fig3_metrics["repetitions"],
        "wall_clock_seconds": fig3_metrics["wall_clock_seconds"],
        "outcome": "SUPPORTED" if fraction > 0.5 else "UNSUPPORTED",
    }
    summary["gradient_claims"] = gradient
    gradient_rows = []
    for claim in ("C1", "C2"):
        entry = gradient[claim]
        values = entry["variance_at_largest_size"]
        gradient_rows.append(
            [
                entry["label"],
                f"{entry['ln_slope_per_qubit']['identity_block']:+.3f}",
                f"{entry['ln_slope_per_qubit']['random']:+.3f}",
                f"{values['identity_block']['mean']:.2e} (sd_rep {values['identity_block']['sd_rep']:.1e}) vs "
                f"{values['random']['mean']:.2e} (sd_rep {values['random']['sd_rep']:.1e}) at {entry['largest_size']} qubits",
                f"{entry['repetitions']} / {EXPECTED_REPETITIONS}",
                f"{entry['wall_clock_seconds']:.0f} s",
                entry["outcome"],
            ]
        )
    gradient_rows.append(
        [
            gradient["C3"]["label"],
            "n/a",
            "n/a",
            f"{fraction:.2f} of identity-block parameters exceed the largest random variance",
            f"{gradient['C3']['repetitions']} / {EXPECTED_REPETITIONS}",
            f"{gradient['C3']['wall_clock_seconds']:.0f} s",
            gradient["C3"]["outcome"],
        ]
    )
    sections += [
        "## Gradient at initialization (baseline state FAIR_AND_REPRODUCED)",
        "Identity blocks against the paper's random-initialization baseline: same "
        "ansatz, depth, observable, input and 200 circuits per point. Locally "
        "executed, paper-accurate scope.",
        table(
            [
                "Claim",
                "ln-slope per qubit, identity block",
                "ln-slope per qubit, random",
                "Evidence",
                "Successful / expected repetitions",
                "Wall-clock time",
                "Outcome",
            ],
            gradient_rows,
        ),
    ]

    # Training claims: paper baseline plus the planned random arm.
    vqe = training_comparison(
        args.fig4,
        "energy",
        "minimize",
        "C5, Fig. 4: 7-qubit Heisenberg VQE (baseline state MISSING_OR_UNFAIR; random arm added)",
        "paper-accurate",
        "CPU",
    )
    qnn = training_comparison(
        args.fig2,
        "accuracy",
        "maximize",
        "C7, Fig. 2: 10-qubit MNIST even/odd QNN (baseline state MISSING_OR_UNFAIR; random arm added)",
        "paper-accurate",
        "CPU",
    )
    merlin = training_comparison(
        args.merlin_fig2,
        "accuracy",
        "maximize",
        "MerLin adaptation of Fig. 2: 8-mode, 4-photon classifier (adaptation, not the reproduction)",
        "reduced-scope, simulator",
        "CPU",
    )
    classical = load_json(args.classical / "metrics.json")
    merlin_classical = load_json(args.merlin_classical / "metrics.json")

    def paper_row(name: str, key: str, figure: str, iteration: int) -> list[str]:
        data = paper[figure]
        value = axis_value(
            data[f"{key}_y"][data["iterations"].index(iteration)], data["y_axis"]
        )
        return [
            f"{name} (paper)",
            ARM_ROLES[key],
            f"paper-reported, read from the vector figure at iteration {iteration}",
            "one batch of 200 trials",
            "n/a",
            f"{value:.4f}",
            "not available",
            "as stated in the paper",
            "as in the paper",
            "not reported",
            "PARTIALLY_COMMENSURABLE (single batch, figure-read)",
        ]

    def classical_row(metrics: dict, features: str) -> list[str]:
        matched = metrics["matched_protocol"]
        return [
            "logistic regression",
            "classical context (no claim in the paper)",
            "locally executed (CPU)",
            "context only",
            f"{len(matched['final_accuracy_mean_per_repetition'])} / {EXPECTED_REPETITIONS}",
            f"{matched['final_accuracy_mean']:.4f} (converged fit {metrics['converged']['train_accuracy']:.4f})",
            f"sd_rep {matched['final_accuracy_std_across_repetitions']:.4f}",
            "same images, optimizer, learning rate, updates and data order",
            f"{features} + 1 parameters",
            f"{metrics['wall_clock_seconds']:.0f} s",
            "INCOMPARABLE for the trainability claim (different model class); context only",
        ]

    summary["training_claims"] = {"C5": vqe, "C7": qnn, "merlin_fig2": merlin}
    summary["classical_context"] = {
        "qubit_task": classical["matched_protocol"]["final_accuracy_mean"],
        "merlin_task": merlin_classical["matched_protocol"]["final_accuracy_mean"],
    }
    sections += training_section(
        vqe,
        [
            paper_row("identity_block", "identity_block", "fig4a", 290),
            paper_row("zeros", "zeros", "fig4a", 290),
        ],
    )
    sections += training_section(
        qnn,
        [
            paper_row("identity_block", "identity_block", "fig2a", 600),
            paper_row("zeros", "zeros", "fig2a", 600),
            classical_row(classical, "1024"),
        ],
    )
    sections += training_section(merlin, [classical_row(merlin_classical, "64")])
    sections.append(
        "The MerLin rows are compared with each other only. Against the qubit rows "
        "they are PARTIALLY_COMMENSURABLE: same question and protocol, but a "
        "different system (8 modes and 4 photons, 8x8 images) and a simulator of an "
        "adaptation; they are not ranked with the qubit rows."
    )

    scaling = []
    for run_dir in args.scaling:
        config = source_config(run_dir)
        qubits = config["circuit"]["num_qubits"]
        comparison = training_comparison(
            run_dir,
            "energy",
            "minimize",
            f"Extension (advantage evidence): Fig. 4 protocol at {qubits} qubits",
            "partial (100 trials instead of 200; not in the paper)",
            "CPU",
        )
        scaling.append(comparison)
        sections += training_section(comparison, [])
    summary["scaling_extension"] = scaling

    merlin_scaling = []
    for run_dir in args.merlin_scaling:
        photonic = source_config(run_dir)["photonic"]
        trials = load_json(run_dir / "metrics.json")["trials"]
        comparison = training_comparison(
            run_dir,
            "accuracy",
            "maximize",
            "Extension (advantage evidence): MerLin classifier at "
            f"{photonic['num_modes']} modes, {photonic['num_modes'] // 2} photons",
            f"partial ({trials} trials; not in the paper), simulator",
            "CPU",
        )
        merlin_scaling.append(comparison)
        sections += training_section(comparison, [])
    if merlin_scaling:
        sections.append(
            "The image size and the filled fraction of the input space change with "
            "the mode count (64, 128, 512 pixels on 70, 252, 924 input states), so "
            "the MerLin sizes are different tasks: compare the arms within a size, "
            "not accuracies across sizes."
        )
    summary["merlin_scaling_extension"] = merlin_scaling

    # Photonic energy minimization: tables only (7 sizes would crowd the bar
    # figure; utils/plot_scaling_comparison.py draws them against the size).
    merlin_vqe = []
    for run_dir in args.merlin_vqe:
        photonic = source_config(run_dir)["photonic"]
        trials = load_json(run_dir / "metrics.json")["trials"]
        comparison = training_comparison(
            run_dir,
            "energy",
            "minimize",
            "Extension (advantage evidence): MerLin pair-ring energy at "
            f"{photonic['num_modes']} modes, {photonic['num_modes'] // 2} photons",
            f"partial ({trials} trials; not in the paper), simulator",
            "CPU",
        )
        merlin_vqe.append(comparison)
        sections += training_section(comparison, [])
    if merlin_vqe:
        sections.append(
            "The pair-ring energy is diagonal in the photon-number basis and is not "
            "the paper's Heisenberg Hamiltonian. Identity blocks and zeros start at "
            "the energy of the prepared input, +m/4, random phases near 0. All "
            "trials of the zeros arm are the same circuit (no data, no random "
            "phase), hence its zero spread."
        )
    summary["merlin_vqe_extension"] = merlin_vqe

    # Figure: final metric per arm for every training comparison.
    panels = (
        [
            (vqe, "gap_to_ground", "energy gap to ground"),
            (qnn, "metric", "training accuracy"),
            (merlin, "metric", "training accuracy"),
        ]
        + [(entry, "gap_to_ground", "energy gap to ground") for entry in scaling]
        + [(entry, "metric", "training accuracy") for entry in merlin_scaling]
    )
    figure, axes = plt.subplots(1, len(panels), figsize=(3.6 * len(panels), 3.6))
    axes = np.atleast_1d(axes)
    for axis, (comparison, key, ylabel) in zip(axes, panels):
        arms = list(comparison["rows"])
        axis.bar(
            arms,
            [comparison["rows"][arm][key] for arm in arms],
            yerr=[comparison["rows"][arm]["sd_rep"] for arm in arms],
            capsize=4,
            color=["tab:blue", "tab:orange", "tab:green"][: len(arms)],
        )
        axis.set_ylabel(ylabel)
        axis.set_title(
            comparison["label"].split(":")[0]
            + "\n"
            + comparison["rows"][arms[0]]["scope"],
            fontsize=7,
        )
        axis.tick_params(axis="x", labelsize=7)
    figure.suptitle(
        "Final value per initialization (mean of 3 repetitions, bars: sd across "
        "repetitions); locally executed; same circuit and budget within a panel",
        fontsize=7,
        y=0.995,
    )
    figure.tight_layout()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    figure_path = args.output_dir / "comparison_training.png"
    figure.savefig(figure_path, dpi=150)
    plt.close(figure)

    (args.output_dir / "comparison.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    (args.output_dir / "comparison.md").write_text(
        "\n\n".join(sections) + "\n", encoding="utf-8"
    )
    logger.info("Wrote comparison.md, comparison.json and %s", figure_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
