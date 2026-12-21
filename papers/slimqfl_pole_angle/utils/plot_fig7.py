"""Plot SlimQFL accuracy against N, L and B at -20 dB (paper Fig. 7).

Usage (repository root)::

    .venv/bin/python papers/slimqfl_pole_angle/utils/plot_fig7.py \
        --sweep-dir papers/slimqfl_pole_angle/outdir/sweeps/fig7_scaling \
        --out papers/slimqfl_pole_angle/results

Each panel shows the last-10-round mean test accuracy per seed (dots), its
mean +- sample std (bar), and the paper value read from Fig. 7 at about round
200 (hollow marker, +-3 points). The figure goes to the sweep directory and to
every ``--out`` directory.
"""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PROJECT_DIR), str(PROJECT_DIR.parents[1])]
sys.path.insert(0, str(PROJECT_DIR / "utils"))

from lib.analysis import load_sweep_runs  # noqa: E402
from report_results import METRIC, PAPER_FIG7  # noqa: E402

BASELINE = {
    "federated.num_devices": 10,
    "training.local_iterations": 10,
    "training.batch_size": 32,
}
PANEL_LABELS = {
    "federated.num_devices": "number of devices N",
    "training.local_iterations": "local iterations L",
    "training.batch_size": "batch size B",
}
OURS_COLOR = "#257de0"
PAPER_COLOR = "#f47230"


def setting_of(snapshot: dict) -> dict:
    """The three Fig. 7 hyperparameters of one run."""
    return {
        "federated.num_devices": snapshot["federated"]["num_devices"],
        "training.local_iterations": snapshot["training"]["local_iterations"],
        "training.batch_size": snapshot["training"]["batch_size"],
    }


def main() -> int:
    """Parse arguments and write the figure."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sweep-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, action="append", required=True)
    args = parser.parse_args()
    _, records = load_sweep_runs(args.sweep_dir)
    # The baseline (10, 10, 32) is in all three plan groups; key by seed so a
    # repeated identical run is counted once.
    points = defaultdict(dict)
    for record in records:
        setting = setting_of(record["snapshot"])
        for path in PAPER_FIG7:
            others_at_baseline = all(
                setting[other] == BASELINE[other] for other in BASELINE if other != path
            )
            if others_at_baseline:
                points[(path, setting[path])][record["seed"]] = float(
                    record["metrics"][METRIC]
                )
    if not points:
        raise ValueError(f"No completed runs in {args.sweep_dir}")

    figure, axes = plt.subplots(1, 3, figsize=(12.0, 3.6), sharey=True)
    for axis, (path, paper_values) in zip(axes, PAPER_FIG7.items(), strict=True):
        values = sorted(paper_values)
        positions = np.arange(len(values))
        for position, value in zip(positions, values, strict=True):
            observed = list(points.get((path, value), {}).values())
            if observed:
                jitter = np.linspace(-0.08, 0.08, len(observed))
                axis.plot(
                    position + jitter, observed, "o", ms=4, color=OURS_COLOR, alpha=0.45
                )
                axis.errorbar(
                    position,
                    np.mean(observed),
                    yerr=np.std(observed, ddof=1) if len(observed) > 1 else 0,
                    fmt="s",
                    ms=7,
                    color=OURS_COLOR,
                    capsize=4,
                    lw=1.6,
                )
            axis.plot(
                position + 0.25,
                paper_values[value],
                "o",
                ms=8,
                mfc="white",
                mec=PAPER_COLOR,
                mew=2,
            )
        axis.set_xticks(positions, [str(v) for v in values])
        axis.set_xlabel(PANEL_LABELS[path])
        axis.grid(True, axis="y", color="#e5e5e5", lw=0.6)
        axis.set_ylim(0, 1)
        for spine in ("top", "right"):
            axis.spines[spine].set_visible(False)
    axes[0].set_ylabel("test accuracy (last-10-round mean)")
    handles = [
        plt.Line2D(
            [],
            [],
            marker="s",
            color=OURS_COLOR,
            ls="none",
            label="ours: mean +- std over seeds",
        ),
        plt.Line2D(
            [],
            [],
            marker="o",
            color=OURS_COLOR,
            alpha=0.45,
            ls="none",
            label="ours: one seed",
        ),
        plt.Line2D(
            [],
            [],
            marker="o",
            mfc="white",
            mec=PAPER_COLOR,
            mew=2,
            ls="none",
            label="paper Fig. 7 (~round 200)",
        ),
    ]
    figure.legend(
        handles=handles, loc="lower center", ncol=3, fontsize=8, frameon=False
    )
    figure.suptitle(
        "Reproduction of Fig. 7: SlimQFL at -20 dB, mini-MNIST (inferred protocol: u_whole = 8, "
        "Algorithm-2 aggregation; other settings at N=10, L=10, B=32)",
        fontsize=10,
    )
    figure.tight_layout(rect=(0, 0.08, 1, 0.94))
    for directory in [args.sweep_dir, *args.out]:
        directory.mkdir(parents=True, exist_ok=True)
        figure.savefig(directory / "fig7_scaling.png", dpi=160)
        figure.savefig(directory / "fig7_scaling.pdf")
    plt.close(figure)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
