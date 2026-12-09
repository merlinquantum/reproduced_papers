"""Plot the Phase 5 fair comparison for E1 from ``e1_fair_comparison.json``.

Reads only the structured comparison written by ``utils/compare_e1_fair.py`` and
writes ``e1_fair_comparison.png`` to ``--out``.

Panels
------
1. Test field MSE over the first 100 rollout steps: one dot per seed, bar = mean
   over seeds (released loss, prior weight 1,000).
2. Prior fit: JS divergence to the test histogram (log axis), same seeds.
3. Paper-text loss at prior weight 1e4, seed 0 only (log axis, preliminary).

Usage::

    python utils/plot_e1_fair.py --comparison results/e1_fair_comparison.json --out results
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# Okabe–Ito colours, the same per arm as in plot_e1_sweep.py.
ARM_COLORS = {
    "A0_none": "#000000",
    "A1_qcbm": "#0072B2",
    "A1P_photonic": "#D55E00",
    "A2_empirical": "#E69F00",
    "A3_gmm": "#009E73",
    "A5_uniform": "#CC79A7",
}
DIAG_ARMS = {
    "D3_A1_fixed_l1e4": "A1_qcbm",
    "DP3_A1P_fixed_l1e4": "A1P_photonic",
    "DG3_A3_fixed_l1e4": "A3_gmm",
    "D4_A2_fixed_l1e4": "A2_empirical",
}
SCOPE_LABEL = (
    "partial · reduced-scope (25% traj., 30 epochs, 3 seeds); locally executed. "
    "Prior parameters: QCBM 240, photonic 156 (MerLin adaptation, simulated), "
    "mixture 240, histogram 0 trainable / 1,024 stored."
)


def short_label(arm: dict) -> str:
    """Arm name with its trainable prior parameter count on a second line."""
    code, _, description = arm["name"].partition(" ")
    return f"{code}\n{description.replace(chr(32), chr(10))}\n({arm['prior_trainable_params']} p)"


def plot_comparison(comparison: dict, out_path: Path) -> None:
    """Draw the three-panel comparison figure and save it to ``out_path``."""
    arms = comparison["arms"]
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.2))

    forecast_axis = axes[0]
    for position, (key, arm) in enumerate(arms.items()):
        values = np.array(arm["mse_first_k"]["values"])
        forecast_axis.bar(position, values.mean(), color=ARM_COLORS[key], alpha=0.35)
        forecast_axis.scatter(
            np.full(values.size, position), values, color=ARM_COLORS[key], zorder=3
        )
    forecast_axis.set_xticks(range(len(arms)))
    forecast_axis.set_xticklabels(
        [short_label(arm) for arm in arms.values()], fontsize=8
    )
    forecast_axis.set_ylabel("Test field MSE, first 100 steps (lower is better)")
    forecast_axis.set_title(
        "Forecast, released loss, prior weight 1,000\n"
        "dots = seeds, bar = mean; no pair separates except QCBM > uniform",
        fontsize=10,
    )

    fit_axis = axes[1]
    # The no-prior arm has no prior distribution, so its JS entry is NaN.
    fitted = {
        key: arm
        for key, arm in arms.items()
        if np.isfinite(arm["prior_js_test"]["mean"])
    }
    for position, (key, arm) in enumerate(fitted.items()):
        values = np.array(arm["prior_js_test"]["values"])
        fit_axis.scatter(
            np.full(values.size, position), values, color=ARM_COLORS[key], zorder=3
        )
    fit_axis.set_yscale("log")
    fit_axis.set_xticks(range(len(fitted)))
    fit_axis.set_xticklabels([short_label(arm) for arm in fitted.values()], fontsize=8)
    fit_axis.set_ylabel("Prior JS divergence to test histogram (log)")
    fit_axis.set_title("Prior fit quality, same target and fit protocol", fontsize=10)

    diag_axis = axes[2]
    diagnostics = comparison["paper_text_loss_seed0"]
    for position, (label, record) in enumerate(diagnostics.items()):
        diag_axis.bar(
            position, record["mse_first_k"], color=ARM_COLORS[DIAG_ARMS[label]]
        )
        diag_axis.text(
            position,
            record["mse_first_k"] * 1.3,
            f"{record['mse_first_k']:.3g}",
            ha="center",
            fontsize=8,
        )
    diag_axis.set_yscale("log")
    diag_axis.set_xticks(range(len(diagnostics)))
    diag_axis.set_xticklabels(
        [short_label(arms[DIAG_ARMS[label]]) for label in diagnostics], fontsize=8
    )
    diag_axis.set_ylabel("Test field MSE, first 100 steps (log)")
    diag_axis.set_title(
        "Paper-text loss, prior weight 1e4\nseed 0 only: preliminary", fontsize=10
    )

    paper = comparison["paper_reported"]
    fig.suptitle(
        "E1 (KS) fair comparison. "
        f"Paper-reported, not shown: QCBM prior vs no prior, field MSE gain "
        f"{paper['field_mse_first_100_relative_gain_pct']} %",
        fontsize=11,
    )
    fig.text(0.5, 0.005, SCOPE_LABEL, ha="center", fontsize=8)
    fig.tight_layout(rect=(0, 0.035, 1, 0.95))
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--comparison", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="Output directory")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    out_path = args.out / "e1_fair_comparison.png"
    plot_comparison(json.loads(args.comparison.read_text()), out_path)
    print(out_path)


if __name__ == "__main__":
    main()
