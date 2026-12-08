"""Scaling of the training result: qubit VQE against a MerLin training run.

Usage (from ``papers/BP_identity_init``)::

    python utils/plot_scaling_comparison.py \
        --qubit RUN_7Q MERGED_10Q MERGED_12Q \
        --photonic MERGED_8M MERGED_10M MERGED_12M \
        [--photonic-kind classifier|vqe] \
        --output results/scaling_qubit_vs_photonic.png

The two systems solve different tasks (energy of a Heisenberg ring against
either the training accuracy of an image classifier or a photon-number energy
on the mesh), so they are drawn in separate panels and never on one axis. Top row: final value of every
initialization against the system size. Bottom row: identity blocks minus
random initialization, signed so that positive means identity blocks are
ahead. Error bars are the standard deviation across the 3 repetitions.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from compare_fair import source_config

logger = logging.getLogger(__name__)

ARMS = ("identity_block", "zeros", "random")
ARM_LABELS = {
    "identity_block": "identity block",
    "zeros": "zeros",
    "random": "random",
}
# Fixed categorical order, validated for colour-vision deficiency.
ARM_COLORS = {"identity_block": "#257de0", "zeros": "#00b894", "random": "#f47230"}
TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e6e6e6"


def load_json(path: Path) -> dict:
    """Read a JSON file."""
    return json.loads(path.read_text(encoding="utf-8"))


def system_size(run_dir: Path) -> int:
    """Return the number of qubits or modes of a training run.

    Parameters
    ----------
    run_dir : pathlib.Path
        Training run or merged shards.

    Returns
    -------
    int
        ``circuit.num_qubits`` or ``photonic.num_modes`` of the source config.
    """
    config = source_config(run_dir)
    if "photonic" in config:
        return int(config["photonic"]["num_modes"])
    return int(config["circuit"]["num_qubits"])


def per_repetition_values(run_dir: Path, value_key: str) -> dict[str, np.ndarray]:
    """Return the final per-repetition value of every arm.

    Parameters
    ----------
    run_dir : pathlib.Path
        Training run or merged shards.
    value_key : str
        ``"energy"`` (returned as the fraction ``E / E0`` of the exact ground
        energy, 1 at the ground state) or ``"accuracy"``.

    Returns
    -------
    dict[str, numpy.ndarray]
        One array of length 3 per arm.
    """
    metrics = load_json(run_dir / "metrics.json")
    values = {}
    for arm in ARMS:
        finals = np.asarray(
            metrics["arms"][arm][f"final_{value_key}_mean_per_repetition"]
        )
        if value_key == "energy":
            finals = finals / metrics["exact_ground_energy"]
        values[arm] = finals
    return values


def draw_panels(
    axis_top,
    axis_bottom,
    run_dirs,
    value_key,
    size_label,
    value_label,
    gap_label_offset,
):
    """Draw the final values (top) and the identity-minus-random gap (bottom).

    Parameters
    ----------
    axis_top, axis_bottom : matplotlib.axes.Axes
        Axes of one column.
    run_dirs : list[pathlib.Path]
        Training runs, one per system size, in increasing size.
    value_key : str
        ``"energy"`` or ``"accuracy"``.
    size_label, value_label : str
        Axis labels.
    gap_label_offset : tuple[int, int]
        Offset in points of the value labels of the bottom panel, chosen per
        column so that they do not sit on the line.
    """
    sizes = [system_size(run_dir) for run_dir in run_dirs]
    values = [per_repetition_values(run_dir, value_key) for run_dir in run_dirs]
    # End-of-line labels: keep them at least 7% of the value range apart so
    # two close lines do not print their names on top of each other.
    last_means = {arm: values[-1][arm].mean() for arm in ARMS}
    all_means = [entry[arm].mean() for entry in values for arm in ARMS]
    min_separation = 0.07 * (max(all_means) - min(all_means))
    label_heights: dict[str, float] = {}
    previous_height = -np.inf
    for arm in sorted(ARMS, key=last_means.get):
        label_heights[arm] = max(last_means[arm], previous_height + min_separation)
        previous_height = label_heights[arm]

    for arm in ARMS:
        means = [entry[arm].mean() for entry in values]
        spreads = [entry[arm].std() for entry in values]
        axis_top.errorbar(
            sizes,
            means,
            yerr=spreads,
            color=ARM_COLORS[arm],
            linewidth=2,
            marker="o",
            markersize=7,
            markeredgecolor="white",
            markeredgewidth=1.5,
            capsize=3,
            label=ARM_LABELS[arm],
        )
        axis_top.annotate(
            ARM_LABELS[arm],
            (sizes[-1], label_heights[arm]),
            xytext=(8, 0),
            textcoords="offset points",
            va="center",
            fontsize=9,
            color=TEXT_PRIMARY,
        )
    axis_top.set_ylabel(value_label, color=TEXT_SECONDARY)

    # Per-repetition difference: the repetitions share seeds across arms.
    gaps = [entry["identity_block"] - entry["random"] for entry in values]
    gap_means = [gap.mean() for gap in gaps]
    axis_bottom.axhline(0, color=TEXT_SECONDARY, linewidth=1)
    axis_bottom.errorbar(
        sizes,
        gap_means,
        yerr=[gap.std() for gap in gaps],
        color=TEXT_PRIMARY,
        linewidth=2,
        marker="o",
        markersize=7,
        markeredgecolor="white",
        markeredgewidth=1.5,
        capsize=3,
    )
    # With many sizes, label only the first, the last and the extremes so the
    # numbers do not collide; the axis carries the rest.
    labelled = set(range(len(sizes)))
    if len(sizes) > 4:
        labelled = {
            0,
            len(sizes) - 1,
            int(np.argmax(gap_means)),
            int(np.argmin(gap_means)),
        }
    for index, (size, gap) in enumerate(zip(sizes, gap_means)):
        if index not in labelled:
            continue
        axis_bottom.annotate(
            f"{gap:+.3f}",
            (size, gap),
            xytext=gap_label_offset,
            textcoords="offset points",
            ha="right",
            fontsize=9,
            color=TEXT_PRIMARY,
        )
    axis_bottom.set_ylabel(
        f"identity block minus random\n({value_label})", color=TEXT_SECONDARY
    )
    axis_bottom.set_xlabel(size_label, color=TEXT_SECONDARY)
    for axis in (axis_top, axis_bottom):
        axis.set_xticks(sizes)
        axis.set_xlim(sizes[0] - 1.2, sizes[-1] + 2.2)
        axis.grid(axis="y", color=GRID, linewidth=1)
        axis.set_axisbelow(True)
        axis.tick_params(colors=TEXT_SECONDARY, length=0)
        for side in ("top", "right", "left"):
            axis.spines[side].set_visible(False)
        axis.spines["bottom"].set_color(GRID)


# What the photonic column shows, per kind of MerLin training run.
PHOTONIC_PANELS = {
    "classifier": {
        "value_key": "accuracy",
        "value_label": "training accuracy",
        "title": "Passive MZI mesh (MerLin): image classifier, 600 updates",
        "note": (
            "Trials per repetition: 200, 100, 100 (qubits); 200, 100, 8 (modes). "
            "The image task changes with the mode count."
        ),
    },
    "vqe": {
        "value_key": "energy",
        "value_label": "fraction of ground energy reached",
        "title": "Passive MZI mesh (MerLin): pair-ring energy, 300 updates",
        "note": (
            "Trials per repetition: 200, 100, 100 (qubits); 100 (modes). The "
            "photonic energy is diagonal in photon number (not the Heisenberg "
            "ring); there, identity block and zeros start m/4 above random."
        ),
    },
}


def main(argv: list[str] | None = None) -> int:
    """Draw the scaling comparison figure."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--qubit", type=Path, nargs="+", required=True)
    parser.add_argument("--photonic", type=Path, nargs="+", required=True)
    parser.add_argument(
        "--photonic-kind", choices=sorted(PHOTONIC_PANELS), default="classifier"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    figure, axes = plt.subplots(2, 2, figsize=(10, 6.6), sharex="col")
    draw_panels(
        axes[0, 0],
        axes[1, 0],
        args.qubit,
        "energy",
        "qubits",
        "fraction of ground energy reached",
        gap_label_offset=(-7, 7),
    )
    photonic = PHOTONIC_PANELS[args.photonic_kind]
    draw_panels(
        axes[0, 1],
        axes[1, 1],
        args.photonic,
        photonic["value_key"],
        "modes (photons = modes / 2)",
        photonic["value_label"],
        gap_label_offset=(-7, -13),
    )
    axes[0, 0].set_title(
        "Qubit gate circuit: Heisenberg VQE, 300 updates",
        fontsize=10,
        color=TEXT_PRIMARY,
        loc="left",
    )
    axes[0, 1].set_title(
        photonic["title"],
        fontsize=10,
        color=TEXT_PRIMARY,
        loc="left",
    )
    axes[0, 0].legend(frameon=False, fontsize=9, loc="lower left")
    figure.suptitle(
        "Under a fixed budget, random initialization falls behind as the qubit "
        "circuit grows; on the photonic mesh it does not",
        fontsize=11,
        color=TEXT_PRIMARY,
        x=0.02,
        ha="left",
    )
    figure.text(
        0.02,
        0.005,
        "Different tasks per column: compare trends, not values. Mean of 3 "
        "repetitions, bars: sd across repetitions. " + photonic["note"],
        fontsize=7.5,
        color=TEXT_SECONDARY,
        wrap=True,
    )
    figure.tight_layout(rect=(0, 0.04, 1, 0.96))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, dpi=150)
    plt.close(figure)
    logger.info("Wrote %s", args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
