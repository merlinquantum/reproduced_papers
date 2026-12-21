"""Build the paper-versus-reproduction tables from finished run directories.

Usage (from ``papers/BP_identity_init``)::

    python utils/summarize_results.py \
        --fig1a outdir/run_A --fig1b outdir/run_B --fig3 outdir/run_C \
        --fig4 outdir/run_D --fig2 outdir/fig2_merged \
        --classical outdir/run_E --haar outdir/run_F --output-dir results

Reads the structured artifacts of each run (``metrics.json`` and the ``.npz``
files) and the paper's figure data in ``results/paper_figure_data.json``, and
writes ``results/summary.json`` and ``results/summary.md``. Every number in the
tables is computed here; none is typed by hand.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

# Fig. 1 is read as the gradient of the gate next to the measurement (last
# layer, qubit 0).
FIG1_PARAMETER = "last_layer"


def axis_value(coordinate: float, axis: dict) -> float:
    """Convert an SVG coordinate to a data value with two axis ticks.

    Parameters
    ----------
    coordinate : float
        SVG coordinate of the point.
    axis : dict
        ``{"scale": "linear" | "log10", "ticks": [[coord, value], [coord, value]]}``.

    Returns
    -------
    float
        Data value.
    """
    (first_coordinate, first_value), (second_coordinate, second_value) = axis["ticks"]
    if axis["scale"] == "log10":
        first_value, second_value = math.log10(first_value), math.log10(second_value)
    fraction = (coordinate - first_coordinate) / (second_coordinate - first_coordinate)
    value = first_value + fraction * (second_value - first_value)
    return 10**value if axis["scale"] == "log10" else value


def _load_metrics(run_dir: Path) -> dict:
    return json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))


def gradient_variance_rows(run_dir: Path, paper: dict) -> list[dict]:
    """Compare Fig. 1 curves point by point.

    Parameters
    ----------
    run_dir : pathlib.Path
        ``gradient_variance`` run directory.
    paper : dict
        One of the ``fig1a`` / ``fig1b`` entries of the paper figure data.

    Returns
    -------
    list[dict]
        One row per arm and qubit count: paper value, reproduced mean and
        standard deviation across repetitions, and their ratio.
    """
    metrics = _load_metrics(run_dir)
    rows = []
    for arm_name in ("identity_block", "random"):
        by_count = metrics["arms"][arm_name]["reported_parameters"][FIG1_PARAMETER][
            "variance_by_qubit_count"
        ]
        for qubit_count, coordinate in zip(
            paper["qubit_counts"], paper[f"{arm_name}_y"]
        ):
            paper_value = axis_value(coordinate, paper["y_axis"])
            entry = by_count[str(qubit_count)]
            rows.append(
                {
                    "arm": arm_name,
                    "qubits": qubit_count,
                    "paper": paper_value,
                    "reproduced_mean": entry["mean"],
                    "reproduced_std_across_repetitions": entry[
                        "std_across_repetitions"
                    ],
                    "ratio_reproduced_to_paper": entry["mean"] / paper_value,
                }
            )
    return rows


def log_slope(qubit_counts: list[int], values: list[float]) -> float:
    """Slope of ``ln(value)`` against the qubit count."""
    slope, _ = np.polyfit(np.asarray(qubit_counts), np.log(np.asarray(values)), 1)
    return float(slope)


def training_curve_rows(
    run_dir: Path, paper: dict, value_key: str, arm_names: list[str]
) -> list[dict]:
    """Compare training curves at the iterations plotted in the paper.

    Parameters
    ----------
    run_dir : pathlib.Path
        ``training`` run directory (single run or merged shards).
    paper : dict
        ``fig2a`` or ``fig4a`` entry of the paper figure data.
    value_key : str
        ``"accuracy"`` or ``"energy"``.
    arm_names : list[str]
        Arms to report; arms missing from the paper get no paper value.

    Returns
    -------
    list[dict]
        One row per arm and iteration with the paper value (when the paper
        shows that arm) and the reproduced mean across repetitions, the
        standard deviation of that mean across repetitions, and the mean
        standard deviation across trials.
    """
    metrics = _load_metrics(run_dir)
    rows = []
    for arm_name in arm_names:
        repetitions = metrics["arms"][arm_name]["repetitions"]
        by_iteration = [
            {point["iteration"]: point[value_key] for point in entry["evaluations"]}
            for entry in repetitions
        ]
        for index, iteration in enumerate(paper["iterations"]):
            if iteration not in by_iteration[0]:
                continue
            means = [values[iteration]["mean"] for values in by_iteration]
            trial_stds = [values[iteration]["std"] for values in by_iteration]
            paper_key = f"{arm_name}_y"
            paper_value = (
                axis_value(paper[paper_key][index], paper["y_axis"])
                if paper_key in paper
                else None
            )
            rows.append(
                {
                    "arm": arm_name,
                    "iteration": iteration,
                    "paper": paper_value,
                    "reproduced_mean": float(np.mean(means)),
                    "reproduced_std_across_repetitions": float(np.std(means)),
                    "reproduced_std_across_trials": float(np.mean(trial_stds)),
                    "difference": (
                        None
                        if paper_value is None
                        else float(np.mean(means)) - paper_value
                    ),
                }
            )
    return rows


def spread(values: np.ndarray) -> dict:
    """Minimum, median and maximum of an array."""
    return {
        "min": float(values.min()),
        "median": float(np.median(values)),
        "max": float(values.max()),
    }


def paper_spread(coordinates: list[float], axis: dict) -> dict:
    """Convert a stored (min, median, max) coordinate triple to values."""
    return dict(
        zip(("min", "median", "max"), (axis_value(c, axis) for c in coordinates))
    )


def format_number(value: float | None) -> str:
    """Format a table cell."""
    if value is None:
        return "not in paper"
    if value != 0 and abs(value) < 0.01:
        return f"{value:.2e}"
    return f"{value:.4f}"


def markdown_table(headers: list[str], rows: list[list[str]]) -> str:
    """Render a GitHub-flavored Markdown table."""
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """Write ``summary.json`` and ``summary.md``."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for name in ("fig1a", "fig1b", "fig3", "fig4", "fig2", "classical", "haar"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    paper = json.loads(
        (args.output_dir / "paper_figure_data.json").read_text(encoding="utf-8")
    )
    summary: dict = {
        "sources": {
            name: getattr(args, name).as_posix()
            for name in ("fig1a", "fig1b", "fig3", "fig4", "fig2", "classical", "haar")
        }
    }
    sections: list[str] = [
        "# Results summary (generated by `utils/summarize_results.py`)",
        "Reproduced values are means over 3 repetitions of 200 trials; "
        "`sd(rep)` is the standard deviation of the per-repetition value across "
        "the 3 repetitions and `sd(trials)` the standard deviation across the 200 "
        "trials. Paper values are read from the paper's vector figures "
        "(`paper_figure_data.json`) and come from one batch of 200 trials.",
    ]

    for key, title in (
        ("fig1a", "Fig. 1(a): gradient variance, product input"),
        ("fig1b", "Fig. 1(b): gradient variance, MNIST input"),
    ):
        rows = gradient_variance_rows(getattr(args, key), paper[key])
        slopes = {}
        for arm_name in ("identity_block", "random"):
            arm_rows = [row for row in rows if row["arm"] == arm_name]
            counts = [row["qubits"] for row in arm_rows]
            slopes[arm_name] = {
                "paper": log_slope(counts, [row["paper"] for row in arm_rows]),
                "reproduced": log_slope(
                    counts, [row["reproduced_mean"] for row in arm_rows]
                ),
            }
        summary[key] = {"rows": rows, "log_slope_per_qubit": slopes}
        sections.append(f"## {title}")
        sections.append(
            markdown_table(
                ["arm", "qubits", "paper", "reproduced", "sd(rep)", "ratio"],
                [
                    [
                        row["arm"],
                        str(row["qubits"]),
                        format_number(row["paper"]),
                        format_number(row["reproduced_mean"]),
                        format_number(row["reproduced_std_across_repetitions"]),
                        f"{row['ratio_reproduced_to_paper']:.2f}",
                    ]
                    for row in rows
                ],
            )
        )
        sections.append(
            "Slope of ln(variance) per qubit: "
            + "; ".join(
                f"{arm} paper {value['paper']:.3f}, reproduced {value['reproduced']:.3f}"
                for arm, value in slopes.items()
            )
            + "."
        )

    fig3_metrics = _load_metrics(args.fig3)
    fig3_maps = np.load(args.fig3 / fig3_metrics["variance_maps_path"])
    num_qubits = fig3_metrics["qubit_counts"][0]
    fig3: dict = {"arms": {}}
    for arm_name in fig3_metrics["arms"]:
        mean_map = np.mean(
            [
                fig3_maps[f"{arm_name}/n{num_qubits}/rep{repetition}"]
                for repetition in range(fig3_metrics["repetitions"])
            ],
            axis=0,
        )
        fig3["arms"][arm_name] = spread(mean_map)
        if arm_name == "identity_block":
            layer_profile = mean_map.mean(axis=1)
            block_length = mean_map.shape[0] // 2
            fig3["identity_block_layer_profile"] = {
                "block_boundaries_mean": float(
                    layer_profile[
                        [0, block_length - 1, block_length, 2 * block_length - 1]
                    ].mean()
                ),
                "block_centres_mean": float(
                    layer_profile[
                        [
                            block_length // 2 - 1,
                            block_length // 2,
                            block_length + block_length // 2 - 1,
                            block_length + block_length // 2,
                        ]
                    ].mean()
                ),
            }
    random_map = np.mean(
        [
            fig3_maps[f"random/n{num_qubits}/rep{repetition}"]
            for repetition in range(fig3_metrics["repetitions"])
        ],
        axis=0,
    )
    identity_map = np.mean(
        [
            fig3_maps[f"identity_block/n{num_qubits}/rep{repetition}"]
            for repetition in range(fig3_metrics["repetitions"])
        ],
        axis=0,
    )
    fig3["fraction_of_identity_parameters_above_random_maximum"] = float(
        (identity_map > random_map.max()).mean()
    )
    fig3["fraction_of_identity_parameters_above_random_median"] = float(
        (identity_map > np.median(random_map)).mean()
    )
    fig3["paper_identity_block_fig4b_iteration_0"] = paper_spread(
        paper["fig4b"]["iteration_0_min_median_max_y"], paper["fig4b"]["y_axis"]
    )
    fig3["paper_random_visual_range"] = paper["fig3b_visual_estimate"]["variance_range"]
    summary["fig3"] = fig3
    sections.append(
        "## Fig. 3: gradient variance per parameter at initialization (7-qubit VQE)"
    )
    sections.append(
        markdown_table(
            ["quantity", "min", "median", "max"],
            [
                [
                    "paper, identity blocks (Fig. 4(b) at iteration 0)",
                    *[
                        format_number(value)
                        for value in fig3[
                            "paper_identity_block_fig4b_iteration_0"
                        ].values()
                    ],
                ],
                [
                    "reproduced, identity blocks",
                    *[
                        format_number(value)
                        for value in fig3["arms"]["identity_block"].values()
                    ],
                ],
                [
                    "paper, random (visual estimate of Fig. 3(b))",
                    format_number(fig3["paper_random_visual_range"][0]),
                    "",
                    format_number(fig3["paper_random_visual_range"][1]),
                ],
                [
                    "reproduced, random",
                    *[
                        format_number(value)
                        for value in fig3["arms"]["random"].values()
                    ],
                ],
            ],
        )
    )
    profile = fig3["identity_block_layer_profile"]
    sections.append(
        f"Identity blocks, mean over qubits: {profile['block_boundaries_mean']:.3f} at "
        f"the block boundaries and {profile['block_centres_mean']:.3f} at the block "
        "centres. Fraction of identity-block parameters whose variance exceeds the "
        f"largest random-initialization variance: "
        f"{fig3['fraction_of_identity_parameters_above_random_maximum']:.2f}; exceeds "
        f"the random median: "
        f"{fig3['fraction_of_identity_parameters_above_random_median']:.2f}."
    )

    fig4_metrics = _load_metrics(args.fig4)
    fig4_rows = training_curve_rows(
        args.fig4, paper["fig4a"], "energy", ["identity_block", "zeros", "random"]
    )
    summary["fig4"] = {
        "rows": fig4_rows,
        "exact_ground_energy": fig4_metrics["exact_ground_energy"],
        "paper_ground_energy": axis_value(
            paper["fig4a"]["ground_energy_y"], paper["fig4a"]["y_axis"]
        ),
        "final": {
            arm: {
                "mean": values["final_energy_mean"],
                "std_across_repetitions": values["final_energy_std_across_repetitions"],
            }
            for arm, values in fig4_metrics["arms"].items()
        },
    }
    sections.append("## Fig. 4(a): VQE energy during training")
    sections.append(
        f"Ground energy: paper {summary['fig4']['paper_ground_energy']:.3f}, exact "
        f"diagonalization {fig4_metrics['exact_ground_energy']:.4f}. Final (iteration "
        "300) reproduced mean energy: "
        + "; ".join(
            f"{arm} {values['mean']:.4f} (sd(rep) {values['std_across_repetitions']:.4f})"
            for arm, values in summary["fig4"]["final"].items()
        )
        + "."
    )
    sections.append(
        markdown_table(
            [
                "arm",
                "iteration",
                "paper",
                "reproduced",
                "sd(rep)",
                "sd(trials)",
                "difference",
            ],
            [
                [
                    row["arm"],
                    str(row["iteration"]),
                    format_number(row["paper"]),
                    format_number(row["reproduced_mean"]),
                    format_number(row["reproduced_std_across_repetitions"]),
                    format_number(row["reproduced_std_across_trials"]),
                    "" if row["difference"] is None else f"{row['difference']:+.3f}",
                ]
                for row in fig4_rows
            ],
        )
    )

    fig2_metrics = _load_metrics(args.fig2)
    fig2_rows = training_curve_rows(
        args.fig2, paper["fig2a"], "accuracy", ["identity_block", "zeros", "random"]
    )
    fig2_curves = np.load(args.fig2 / fig2_metrics["training_curves_path"])
    fig2b: dict = {
        "paper_iteration_0": paper_spread(
            paper["fig2b"]["iteration_0_min_median_max_y"], paper["fig2b"]["y_axis"]
        ),
        "paper_iteration_600": paper_spread(
            paper["fig2b"]["iteration_600_min_median_max_y"], paper["fig2b"]["y_axis"]
        ),
        "paper_plateau_visual_estimate": paper["fig2b"][
            "plateau_level_visual_estimate"
        ],
        "reproduced": {},
    }
    for quantity in ("expectation_gradient_variance", "gradient_variance"):
        per_repetition = np.stack(
            [
                fig2_curves[f"identity_block/rep{repetition}/{quantity}"]
                for repetition in range(fig2_metrics["repetitions"])
            ]
        )
        # Parameters of the first three qubits, as in Fig. 2(b); mean over the
        # repetitions of the across-trial variance.
        first_three = per_repetition.mean(axis=0)[:, :, :3]
        fig2b["reproduced"][quantity] = {
            "first_update": spread(first_three[0]),
            "last_update": spread(first_three[-1]),
            "mean_of_last_50_updates": spread(first_three[-50:].mean(axis=0)),
        }
    fig1b_metrics = _load_metrics(args.fig1b)
    fig2b["reproduced_plateau_reference_random_10_qubits"] = fig1b_metrics["arms"][
        "random"
    ]["reported_parameters"][FIG1_PARAMETER]["variance_by_qubit_count"]["10"]["mean"]
    classical = _load_metrics(args.classical)
    summary["fig2"] = {
        "rows": fig2_rows,
        "fig2b": fig2b,
        "final": {
            arm: {
                "mean": values["final_accuracy_mean"],
                "std_across_repetitions": values[
                    "final_accuracy_std_across_repetitions"
                ],
            }
            for arm, values in fig2_metrics["arms"].items()
        },
        "classical_logistic_regression": {
            "matched_protocol_final_accuracy_mean": classical["matched_protocol"][
                "final_accuracy_mean"
            ],
            "matched_protocol_final_accuracy_std_across_repetitions": classical[
                "matched_protocol"
            ]["final_accuracy_std_across_repetitions"],
            "converged_train_accuracy": classical["converged"]["train_accuracy"],
        },
    }
    sections.append("## Fig. 2(a): MNIST even/odd training accuracy")
    sections.append(
        markdown_table(
            [
                "arm",
                "iteration",
                "paper",
                "reproduced",
                "sd(rep)",
                "sd(trials)",
                "difference",
            ],
            [
                [
                    row["arm"],
                    str(row["iteration"]),
                    format_number(row["paper"]),
                    format_number(row["reproduced_mean"]),
                    format_number(row["reproduced_std_across_repetitions"]),
                    format_number(row["reproduced_std_across_trials"]),
                    "" if row["difference"] is None else f"{row['difference']:+.3f}",
                ]
                for row in fig2_rows
            ],
        )
    )
    context = summary["fig2"]["classical_logistic_regression"]
    sections.append(
        "Classical context (not in the paper), logistic regression on the same 700 "
        f"images: {context['matched_protocol_final_accuracy_mean']:.4f} after 600 "
        "single-example Adam updates (sd(rep) "
        f"{context['matched_protocol_final_accuracy_std_across_repetitions']:.4f}); "
        f"{context['converged_train_accuracy']:.4f} for a converged full-batch fit."
    )
    sections.append(
        "## Fig. 2(b): gradient variance during QNN training (first three qubits)"
    )
    fig2b_rows = [
        [
            "paper, iteration 0",
            *[format_number(v) for v in fig2b["paper_iteration_0"].values()],
        ],
        [
            "paper, iteration 600",
            *[format_number(v) for v in fig2b["paper_iteration_600"].values()],
        ],
    ]
    for quantity, label in (
        ("expectation_gradient_variance", "reproduced d<ZZ>/dtheta"),
        ("gradient_variance", "reproduced dLoss/dtheta"),
    ):
        for moment, moment_label in (
            ("first_update", "update 1"),
            ("mean_of_last_50_updates", "mean of updates 551-600"),
        ):
            fig2b_rows.append(
                [
                    f"{label}, {moment_label}",
                    *[
                        format_number(v)
                        for v in fig2b["reproduced"][quantity][moment].values()
                    ],
                ]
            )
    sections.append(markdown_table(["quantity", "min", "median", "max"], fig2b_rows))
    sections.append(
        "Plateau reference: paper's dashed line about "
        f"{fig2b['paper_plateau_visual_estimate']:.1e} (visual estimate); reproduced "
        "random-initialization variance at 10 qubits (Fig. 1(b) run) "
        f"{fig2b['reproduced_plateau_reference_random_10_qubits']:.2e}."
    )

    haar = _load_metrics(args.haar)
    summary["haar"] = haar["qubit_counts"]
    sections.append("## Appendix Eq. 33: Haar gradient variance")
    sections.append(
        markdown_table(
            ["qubits", "formula", "Monte Carlo", "ratio"],
            [
                [
                    qubits,
                    format_number(entry["formula_variance"]),
                    format_number(entry["sample_variance"]),
                    f"{entry['ratio_sample_to_formula']:.3f}",
                ]
                for qubits, entry in sorted(
                    haar["qubit_counts"].items(), key=lambda item: int(item[0])
                )
            ],
        )
    )
    sections.append(
        f"{haar['num_samples']} Haar samples per size; expected relative standard "
        "error of a sample variance about "
        f"{math.sqrt(2 / (haar['num_samples'] - 1)):.3f}."
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    (args.output_dir / "summary.md").write_text(
        "\n\n".join(sections) + "\n", encoding="utf-8"
    )
    logger.info(
        "Wrote %s and %s",
        args.output_dir / "summary.json",
        args.output_dir / "summary.md",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
