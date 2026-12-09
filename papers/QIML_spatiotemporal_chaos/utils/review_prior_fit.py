"""Fit quality of the saved seed-0 priors, and optional QCBM refits (review 2026-12-09).

Default (no fitting): Jensen-Shannon divergence of the saved QCBM, mixture,
photonic and all-data priors, and of one 5,000-sample target histogram, to the
test-split value histogram on 1,024 and 128 bins; their standard deviations;
the train-vs-test floor; and the expected squared-L2 sampling noise of a
5,000-sample histogram.

``--refit`` additionally refits QCBMs (about 10-15 min on CPU): three larger
optimisation budgets, and an average of 8 per-trajectory fits as in the
released protocol (which averages up to 500). These are prior fits only; no
forecaster is trained.

Usage (from the paper folder)::

    python utils/review_prior_fit.py [--refit] [--out results/review/prior_fit.json]
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

import numpy as np
import review_common
import torch
from lib.data import load_ks_splits
from lib.priors import _sample_values, jensen_shannon, make_value_binning
from lib.qcbm import fit_qcbm_to_histogram

SAVED = {
    "qcbm_seed0": "S1_A1_seed0",
    "gmm_seed0": "S3_A3_seed0",
    "photonic_seed0": "A1P_seed0",
    "all_data_histogram": "S1_A2_seed0",
}


def coarse(probs, n_bins=128):
    grouped = probs.reshape(n_bins, -1).sum(1)
    return grouped / grouped.sum()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--refit", action="store_true")
    parser.add_argument(
        "--out", type=Path, default=review_common.REVIEW_OUT / "prior_fit.json"
    )
    args = parser.parse_args()
    logging.disable(logging.INFO)
    cfg = review_common.load_run_config("S1_A1_seed0")
    splits = load_ks_splits(cfg)
    train = splits.trajectories["train"][:, :1601]
    binning = make_value_binning(train, 1024)
    train_hist = binning.histogram(train)
    test_hist = binning.histogram(splits.trajectories["test"])
    rng = np.random.default_rng(0)
    priors = {
        name: np.load(review_common.run_dir(run) / "prior.npy")
        for name, run in SAVED.items()
    }
    priors["target_5000_samples_seed0_draw"] = binning.histogram(
        _sample_values(train, 5000, rng)
    )
    centers = binning.centers
    report = {
        "checkpoints": {
            run: review_common.checkpoint_reference(run) for run in SAVED.values()
        },
        "floor_js_train_vs_test": {
            "bins_1024": float(jensen_shannon(train_hist, test_hist)),
            "bins_128": float(jensen_shannon(coarse(train_hist), coarse(test_hist))),
        },
        "expected_l2sq_noise_5000_samples": float((1 - np.sum(test_hist**2)) / 5000),
        "priors": {},
    }
    for name, probs in priors.items():
        mean = (probs * centers).sum()
        report["priors"][name] = {
            "js_test_1024": float(jensen_shannon(probs, test_hist)),
            "js_test_128": float(jensen_shannon(coarse(probs), coarse(test_hist))),
            "l2sq_to_test": float(np.sum((probs - test_hist) ** 2)),
            "sd": float(np.sqrt((probs * (centers - mean) ** 2).sum())),
        }
    if args.refit:
        target = torch.tensor(priors["target_5000_samples_seed0_draw"])
        report["qcbm_refits"] = {}
        for lr, epochs in ((0.01, 500), (0.01, 5000), (0.05, 2000)):
            started = time.time()
            model, history = fit_qcbm_to_histogram(
                target, 10, 8, epochs, lr, 0, 10**9, "x"
            )
            with torch.no_grad():
                probs = model().numpy()
            report["qcbm_refits"][f"lr{lr}_steps{epochs}"] = {
                "final_l2sq_to_target": float(history[-1]),
                "js_test_1024": float(jensen_shannon(probs, test_hist)),
                "seconds": time.time() - started,
            }
        fits = []
        for index in range(8):
            target_i = torch.tensor(
                binning.histogram(_sample_values(train[index], 5000, rng))
            )
            model, _ = fit_qcbm_to_histogram(
                target_i, 10, 8, 500, 0.002, 1000 + index, 10**9, "x"
            )
            with torch.no_grad():
                fits.append(model().numpy())
        average = np.mean(fits, 0)
        report["qcbm_average_of_8_per_trajectory_fits"] = {
            "js_test_1024": float(jensen_shannon(average / average.sum(), test_hist)),
            "mean_single_fit_js_test_1024": float(
                np.mean([jensen_shannon(p, test_hist) for p in fits])
            ),
        }
    print(report)
    review_common.write_json(report, args.out)


if __name__ == "__main__":
    main()
