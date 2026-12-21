"""Physics-limited references for "field MSE over steps 1-100" (review 2026-12-09).

The exact equation (independent ETDRK4, L = 64 pi, dt = 0.25) is started from a
perturbed initial condition at frame 199; the noise levels bracket the trained
models' one-step errors. Also reports two naive references: another
trajectory's frames (correct statistics, wrong phase) and the zero field.
Trajectories 250-295 (step 5) are used only as reference states.

Usage (from the paper folder)::

    python utils/review_ks_physics_reference.py [--data-file PATH] [--out ...]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import review_common
from review_ks_solver import default_data_path, make_integrator

TRAJECTORIES = range(250, 300, 5)
NOISE_LEVELS = (0.0145, 0.037, 0.073)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-file", type=Path, default=None)
    parser.add_argument(
        "--out",
        type=Path,
        default=review_common.REVIEW_OUT / "ks_physics_reference.json",
    )
    args = parser.parse_args()
    source = np.load(args.data_file or default_data_path(), mmap_mode="r")
    integrate = make_integrator(64 * np.pi)
    rng = np.random.default_rng(1)
    report = {"trajectories": list(TRAJECTORIES), "perturbed_exact_solver": {}}
    for noise in NOISE_LEVELS:
        mses, valid_times = [], []
        for index in TRAJECTORIES:
            truth = np.asarray(source[index, 199:700], dtype=np.float64)
            variance = np.mean(truth**2)
            state = truth[0] + noise * rng.standard_normal(truth.shape[1])
            errors = []
            for step in range(1, 501):
                state = integrate(state, 0.25, 2)
                errors.append(np.mean((state - truth[step]) ** 2))
            errors = np.array(errors)
            mses.append(errors[:100].mean())
            normalised = np.sqrt(errors / variance)
            exceeded = normalised > 0.5
            valid_times.append(int(np.argmax(exceeded)) + 1 if exceeded.any() else 500)
        report["perturbed_exact_solver"][str(noise)] = {
            "field_mse_1_100_mean": float(np.mean(mses)),
            "field_mse_1_100_min": float(np.min(mses)),
            "field_mse_1_100_max": float(np.max(mses)),
            "valid_prediction_time_median_steps": float(np.median(valid_times)),
        }
    report["other_trajectory_mse_1_100"] = float(
        np.mean(
            [
                np.mean(
                    (
                        np.asarray(source[j, 200:300])
                        - np.asarray(source[j + 1, 200:300])
                    )
                    ** 2
                )
                for j in TRAJECTORIES
            ]
        )
    )
    report["zero_field_mse_1_100"] = float(
        np.mean([np.mean(np.asarray(source[j, 200:300]) ** 2) for j in TRAJECTORIES])
    )
    print(report)
    review_common.write_json(report, args.out)


if __name__ == "__main__":
    main()
