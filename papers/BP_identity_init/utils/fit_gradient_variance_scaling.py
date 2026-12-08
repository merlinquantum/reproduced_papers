"""Exponential against power-law decay of the gradient variance at initialization.

Usage (from ``papers/BP_identity_init``)::

    python utils/fit_gradient_variance_scaling.py \
        --runs MERGED_8M MERGED_10M ... MERGED_20M \
        --output-dir results

A barren plateau is an exponential decay of the gradient variance with the
system size (Grant et al., Sec. 2). For every initialization the script takes
the gradient variance recorded at the first update of a photonic
energy-minimization run (variance across trials, mean over all phases), and
fits two straight lines: ``log(variance)`` against the number of modes
(exponential decay) and against ``log(modes)`` (power law). It writes
``gradient_variance_scaling.json`` and ``gradient_variance_scaling.png``.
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
from plot_scaling_comparison import (
    ARM_COLORS,
    ARM_LABELS,
    GRID,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
    system_size,
)

logger = logging.getLogger(__name__)

# The zeros arm is one deterministic circuit: its variance across trials is 0.
FITTED_ARMS = ("identity_block", "random")


def initial_gradient_variance(run_dir: Path, arm: str) -> np.ndarray:
    """Return the gradient variance at the first update, one value per repetition.

    Parameters
    ----------
    run_dir : pathlib.Path
        Merged ``merlin_vqe`` run holding ``training_curves.npz``.
    arm : str
        Initialization name.

    Returns
    -------
    numpy.ndarray
        Mean over all phases of the variance across trials, per repetition.
    """
    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    num_repetitions = len(metrics["arms"][arm]["repetitions"])
    curves = np.load(run_dir / "training_curves.npz")
    return np.array(
        [
            curves[f"{arm}/rep{repetition}/gradient_variance"][0].mean()
            for repetition in range(num_repetitions)
        ]
    )


def fit_line(abscissa: np.ndarray, log_variance: np.ndarray) -> dict:
    """Least-squares line through ``log_variance`` with its residuals.

    Parameters
    ----------
    abscissa : numpy.ndarray
        Modes (exponential model) or log of modes (power-law model).
    log_variance : numpy.ndarray
        Natural logarithm of the mean gradient variance.

    Returns
    -------
    dict
        ``slope``, ``intercept``, ``rms_residual`` and ``residuals`` (all in
        units of the natural logarithm of the variance).
    """
    slope, intercept = np.polyfit(abscissa, log_variance, 1)
    residuals = log_variance - (slope * abscissa + intercept)
    return {
        "slope": float(slope),
        "intercept": float(intercept),
        "rms_residual": float(np.sqrt(np.mean(residuals**2))),
        "residuals": residuals.tolist(),
    }


def main(argv: list[str] | None = None) -> int:
    """Fit both decay models and draw the log-log figure."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", type=Path, nargs="+", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    run_dirs = sorted(args.runs, key=system_size)
    sizes = np.array([system_size(run_dir) for run_dir in run_dirs], dtype=float)
    summary = {"num_modes": sizes.astype(int).tolist(), "arms": {}}
    figure, axis = plt.subplots(figsize=(6.4, 4.6))
    dense_sizes = np.linspace(sizes[0], sizes[-1], 200)
    for arm in FITTED_ARMS:
        per_repetition = np.array(
            [initial_gradient_variance(run_dir, arm) for run_dir in run_dirs]
        )
        means = per_repetition.mean(axis=1)
        log_variance = np.log(means)
        exponential = fit_line(sizes, log_variance)
        power_law = fit_line(np.log(sizes), log_variance)
        summary["arms"][arm] = {
            "mean": means.tolist(),
            "sd_rep": per_repetition.std(axis=1).tolist(),
            "consecutive_ratio": (means[:-1] / means[1:]).tolist(),
            "exponential_fit": exponential,
            "power_law_fit": power_law,
        }
        logger.info(
            "%s: power law exponent %+.3f (rms residual %.4f); exponential "
            "rate %+.3f per mode (rms residual %.4f)",
            arm,
            power_law["slope"],
            power_law["rms_residual"],
            exponential["slope"],
            exponential["rms_residual"],
        )
        axis.errorbar(
            sizes,
            means,
            yerr=per_repetition.std(axis=1),
            color=ARM_COLORS[arm],
            linestyle="none",
            marker="o",
            markersize=7,
            markeredgecolor="white",
            markeredgewidth=1.5,
            capsize=3,
            zorder=3,
        )
        axis.plot(
            dense_sizes,
            np.exp(power_law["intercept"]) * dense_sizes ** power_law["slope"],
            color=ARM_COLORS[arm],
            linewidth=2,
        )
        axis.plot(
            dense_sizes,
            np.exp(exponential["intercept"] + exponential["slope"] * dense_sizes),
            color=ARM_COLORS[arm],
            linewidth=1.2,
            linestyle=(0, (4, 3)),
        )
        axis.annotate(
            f"{ARM_LABELS[arm]}: modes^{power_law['slope']:.2f}",
            (sizes[-1], means[-1]),
            # Above the nearly flat identity line, below the falling random
            # line, so neither label sits on its own curve.
            xytext=(-6, 10) if arm == "identity_block" else (-14, -16),
            textcoords="offset points",
            ha="right",
            fontsize=9,
            color=TEXT_PRIMARY,
        )
    axis.set_xscale("log")
    axis.set_yscale("log")
    axis.set_xticks(sizes)
    axis.set_xticklabels([str(int(size)) for size in sizes])
    axis.minorticks_off()
    axis.set_xlabel("modes (photons = modes / 2), log scale", color=TEXT_SECONDARY)
    axis.set_ylabel("gradient variance at initialization", color=TEXT_SECONDARY)
    axis.grid(axis="y", color=GRID, linewidth=1)
    axis.set_axisbelow(True)
    axis.tick_params(colors=TEXT_SECONDARY, length=0)
    for side in ("top", "right", "left"):
        axis.spines[side].set_visible(False)
    axis.spines["bottom"].set_color(GRID)
    axis.set_title(
        "On the mesh, the gradient variance of random phases\n"
        "falls as a power of the size, not exponentially",
        fontsize=11,
        color=TEXT_PRIMARY,
        loc="left",
    )
    figure.text(
        0.02,
        0.01,
        "Solid: power-law fit (straight on these axes). Dashed: exponential fit. "
        "Pair-ring energy, 3 repetitions of 100 trials.",
        fontsize=7.5,
        color=TEXT_SECONDARY,
    )
    figure.tight_layout(rect=(0, 0.04, 1, 1))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output_dir / "gradient_variance_scaling.png", dpi=150)
    plt.close(figure)
    (args.output_dir / "gradient_variance_scaling.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    logger.info("Wrote %s", args.output_dir / "gradient_variance_scaling.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
