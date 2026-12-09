"""Trajectory accuracy and long-horizon statistics of stored no-prior checkpoints.

Review 2026-12-09; no training. For S1 A0 (seed 0), D1, U1, U2 and U3 it rolls
out 500 steps from frame 199 of the 30 test trajectories and reports field MSE,
valid prediction time (normalised error > 0.5), terminal amplitude, late-time
value-distribution JS and log-spectrum error. For U1 it adds spectral energy by
wavenumber band and the spatial profile of the error (10 test trajectories).

Note: the test trajectories were used repeatedly for development (README,
"Status of the test split"); these numbers are exploratory.

Usage (from the paper folder)::

    python utils/review_rollout_diagnostics.py [--out results/review/rollout_diagnostics.json]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import review_common
import torch
from diagnose_e1_gap import load_model
from lib.data import load_ks_splits
from lib.metrics import autoregressive_rollout, time_averaged_spectrum
from lib.priors import jensen_shannon

RUNS = (
    "S1_A0_seed0",
    "D1_A0_e100",
    "U1_A0_long",
    "U2_A0_unitary",
    "U3_A0_long_unitary",
)
CPU = torch.device("cpu")


def first_exceedance(series, threshold, below=False):
    hits = series < threshold if below else series > threshold
    return int(np.argmax(hits)) + 1 if hits.any() else len(series)


def run_metrics(prediction, truth):
    error = np.mean((prediction - truth) ** 2, axis=2)
    variance = np.mean(truth**2)
    valid_time = [first_exceedance(row, 0.5) for row in np.sqrt(error / variance)]
    correlation = np.array(
        [
            [np.corrcoef(p, t)[0, 1] for p, t in zip(pp, tt)]
            for pp, tt in zip(prediction, truth)
        ]
    )
    correlation_lost = [first_exceedance(row, 0.5, below=True) for row in correlation]
    edges = np.linspace(-8, 8, 161)

    def histogram(values):
        counts, _ = np.histogram(np.clip(values.ravel(), -8, 8), edges)
        return counts / counts.sum()

    late_pred, late_true = prediction[:, 400:500], truth[:, 400:500]
    finite = bool(np.isfinite(late_pred).all())
    spec_pred = np.mean([time_averaged_spectrum(x) for x in late_pred], 0)[1:]
    spec_true = np.mean([time_averaged_spectrum(x) for x in late_true], 0)[1:]
    rms500 = np.sqrt(np.mean(prediction[:, -1] ** 2, axis=1))
    return {
        "mse_1_10": float(error[:, :10].mean()),
        "mse_1_25": float(error[:, :25].mean()),
        "mse_1_100": float(error[:, :100].mean()),
        "vpt_median": float(np.median(valid_time)),
        "vpt_range": [int(min(valid_time)), int(max(valid_time))],
        "corr_below_half_median": float(np.median(correlation_lost)),
        "rms500_mean": float(rms500.mean()),
        "rms500_median": float(np.median(rms500)),
        "rms500_max": float(rms500.max()),
        "maxabs500_median": float(np.median(np.abs(prediction[:, -1]).max(1))),
        "late_pdf_js": float(
            jensen_shannon(histogram(late_pred) + 1e-15, histogram(late_true) + 1e-15)
        )
        if finite
        else None,
        "late_logspec_mse": float(
            np.mean((np.log10(spec_pred + 1e-30) - np.log10(spec_true + 1e-30)) ** 2)
        )
        if finite
        else None,
        "late_std_pred": float(late_pred.std()),
        "late_std_true": float(late_true.std()),
    }


def u1_spectral_bands(prediction, truth):
    bands = ((1, 16), (16, 40), (40, 80), (80, 160), (160, 257))
    report = {}
    for lo, hi in ((0, 100), (100, 300), (400, 500)):
        spec_pred = np.mean([time_averaged_spectrum(x[lo:hi]) for x in prediction], 0)
        spec_true = np.mean([time_averaged_spectrum(x[lo:hi]) for x in truth], 0)
        report[f"steps_{lo}_{hi}"] = {
            "energy_ratio_pred_over_true": {
                f"k{a}-{b}": float(spec_pred[a:b].sum() / spec_true[a:b].sum())
                for a, b in bands
            },
            "true_energy_share_k_ge_80": float(
                spec_true[80:].sum() / spec_true[1:].sum()
            ),
        }
    terminal = np.abs(prediction[:, -1])
    report["step500"] = {
        "max_abs": float(terminal.max()),
        "fraction_abs_gt_4": float(np.mean(terminal > 4)),
        "truth_fraction_abs_gt_4": float(np.mean(np.abs(truth) > 4)),
        "rms_edges_pos0_pos511": [
            float(np.sqrt(np.mean(prediction[:, -1, 0] ** 2))),
            float(np.sqrt(np.mean(prediction[:, -1, 511] ** 2))),
        ],
        "rms_interior_20_492": float(
            np.sqrt(np.mean(prediction[:, -1, 20:492] ** 2, 0)).mean()
        ),
    }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--out",
        type=Path,
        default=review_common.REVIEW_OUT / "rollout_diagnostics.json",
    )
    args = parser.parse_args()
    report = {"checkpoints": {}, "runs": {}}
    splits = None
    for name in RUNS:
        cfg = review_common.load_run_config(name)
        if splits is None:
            splits = load_ks_splits(cfg)
            test = splits.trajectories["test"]
            report["split_overlap_train_test"] = sorted(
                set(splits.indices["train"]) & set(splits.indices["test"])
            )
            report["split_overlap_val_test"] = sorted(
                set(splits.indices["val"]) & set(splits.indices["test"])
            )
            truth = test[:, 1:501].astype(np.float64)
            report["zero_field_mse_1_100"] = float(np.mean(test[:, 1:101] ** 2))
        report["checkpoints"][name] = review_common.checkpoint_reference(name)
        model = load_model(review_common.run_dir(name), cfg, 512, CPU)
        prediction = np.stack(
            [autoregressive_rollout(model, tr[0], 500, CPU) for tr in test]
        )
        report["runs"][name] = run_metrics(prediction, truth)
        print(name, report["runs"][name])
        if name == "U1_A0_long":
            report["U1_spectral_bands_10_test_trajectories"] = u1_spectral_bands(
                prediction[:10], truth[:10]
            )
    review_common.write_json(report, args.out)


if __name__ == "__main__":
    main()
