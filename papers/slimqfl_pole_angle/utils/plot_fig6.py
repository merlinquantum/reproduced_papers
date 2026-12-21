"""Plot test-accuracy curves per noise level (paper Fig. 6, or Tables 4-6 for E5).

Usage (repository root)::

    .venv/bin/python papers/slimqfl_pole_angle/utils/plot_fig6.py \
        --sweep-dir papers/slimqfl_pole_angle/outdir/sweeps/e1_main \
        --out papers/slimqfl_pole_angle/results

The figure is written into the sweep directory and into every ``--out``
directory. Curves are the mean over seeds of the per-round test accuracy with a
+-1 sample-std band. Hollow markers at round 200 are the paper values
(Fig. 6 digitised, +-3 points; or Tables 4-6 for Medical MNIST).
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
from report_results import PAPER_FIG6, PAPER_TABLES  # noqa: E402

# Fixed categorical order (dataviz reference palette, light mode); line style
# is the secondary encoding: solid = methods in the paper, dashed = our controls.
METHOD_STYLE = {
    "slimqfl": ("SlimQFL", "#257de0", "-"),
    "vanilla_qfl": ("Vanilla QFL", "#f47230", "-"),
    "slimqfl_pole": ("SlimQFL (pole only)", "#00b894", "-"),
    "classical_fl": ("Classical FL (MLP 16-3-4)", "#f2a600", "-"),
    "classical_slimfl": ("Classical SlimFL (control)", "#ee7fac", "--"),
    "logistic_fl": ("Logistic FL (control)", "#008a17", "--"),
}


def curves_by_setting(sweep_dir: Path) -> dict:
    """Return ``{(method, noise_db): array (seeds, rounds)}`` for the Rayleigh runs."""
    _, records = load_sweep_runs(sweep_dir)
    grouped = defaultdict(list)
    for record in records:
        channel = record["snapshot"]["channel"]
        # Only the E1 protocol cells (u_whole 8, Algorithm 2); a sweep may add
        # severe-outage or per-group cells that belong to other tables.
        if (
            channel["kind"] != "rayleigh"
            or float(channel["u_whole"]) != 8.0
            or record["snapshot"]["federated"]["aggregation"] != "algorithm2"
        ):
            continue
        accuracy = record["metrics"]["history"]["test_accuracy"]
        grouped[(record["metrics"]["method"], float(channel["noise_power_db"]))].append(
            accuracy
        )
    return {key: np.asarray(value) for key, value in grouped.items()}


def plot(curves: dict, paper_values: dict, title: str, outputs: list[Path], name: str):
    """Draw one panel per noise level and save PNG + PDF to every output dir."""
    noise_levels = sorted({noise for _, noise in curves})
    figure, axes = plt.subplots(
        1, len(noise_levels), figsize=(4.2 * len(noise_levels), 3.8), sharey=True
    )
    axes = np.atleast_1d(axes)
    for axis, noise in zip(axes, noise_levels, strict=True):
        for method, (label, color, style) in METHOD_STYLE.items():
            if (method, noise) not in curves:
                continue
            values = curves[(method, noise)]
            rounds = np.arange(1, values.shape[1] + 1)
            mean = values.mean(axis=0)
            std = values.std(axis=0, ddof=1) if len(values) > 1 else 0 * mean
            axis.fill_between(
                rounds, mean - std, mean + std, color=color, alpha=0.15, lw=0
            )
            axis.plot(
                rounds,
                mean,
                color=color,
                ls=style,
                lw=1.6,
                label=f"{label} (n={len(values)})",
            )
            paper = paper_values.get(method, {}).get(noise)
            if paper is not None:
                axis.plot(
                    [rounds[-1]],
                    [paper],
                    marker="o",
                    ms=8,
                    mfc="white",
                    mec=color,
                    mew=2,
                    ls="none",
                    clip_on=False,
                )
        axis.set_title(f"noise power {noise:g} dB", fontsize=10)
        axis.set_xlabel("communication round")
        axis.grid(True, color="#e5e5e5", lw=0.6)
        axis.set_ylim(0, 1)
        for spine in ("top", "right"):
            axis.spines[spine].set_visible(False)
    axes[0].set_ylabel("test accuracy")
    handles, labels = axes[0].get_legend_handles_labels()
    handles.append(
        plt.Line2D([], [], marker="o", mfc="white", mec="#555555", mew=2, ls="none")
    )
    labels.append("paper value at round 200")
    figure.legend(
        handles, labels, loc="lower center", ncol=3, fontsize=8, frameon=False
    )
    figure.suptitle(title, fontsize=10)
    figure.tight_layout(rect=(0, 0.12, 1, 0.92))
    for directory in outputs:
        directory.mkdir(parents=True, exist_ok=True)
        figure.savefig(directory / f"{name}.png", dpi=160)
        figure.savefig(directory / f"{name}.pdf")
    plt.close(figure)


def main() -> int:
    """Parse arguments and write the figure."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sweep-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, action="append", required=True)
    parser.add_argument(
        "--dataset",
        choices=["mini_mnist", "mini_mnist_standardised", "medical_mnist"],
        default="mini_mnist",
    )
    args = parser.parse_args()
    curves = curves_by_setting(args.sweep_dir)
    if not curves:
        raise ValueError(f"No completed Rayleigh runs in {args.sweep_dir}")
    if args.dataset == "mini_mnist":
        paper, name = PAPER_FIG6, "fig6_accuracy_vs_round"
        title = (
            "Reproduction of Fig. 6, mini-MNIST\n(inferred protocol: u_whole = 8, "
            "u_pole = 0.8, Algorithm-2 aggregation; mean +- std over seeds)"
        )
    elif args.dataset == "mini_mnist_standardised":
        paper, name = PAPER_FIG6, "fig6_accuracy_vs_round_std_encoding"
        title = (
            "Fig. 6 with the standardised (torchquantum) encoding, mini-MNIST\n"
            "(encoding sensitivity; u_whole = 8, u_pole = 0.8, Algorithm 2; "
            "mean +- std over seeds)"
        )
    else:
        paper, name = PAPER_TABLES, "e5_medical_accuracy_vs_round"
        title = (
            "Medical MNIST AbdomenCT vs HeadCT (Tables 4-6)\n(inferred protocol and "
            "seeded 7000/3000 split; mean +- std over seeds)"
        )
    plot(curves, paper, title, [args.sweep_dir, *args.out], name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
