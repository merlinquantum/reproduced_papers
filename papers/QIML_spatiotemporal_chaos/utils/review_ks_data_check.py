"""Independent check of the released KS data (review 2026-12-09; no training).

1. Regress du/dframe on [u u_x, u_xx, u_xxxx] (trajectory 0, frames 199-259) to
   test the equation and infer the grid spacing h, domain length L and frame
   interval dt, which the paper does not state.
2. Re-integrate frames with an independent ETDRK4 solver and compare.
3. Finite-time largest Lyapunov exponent (one trajectory) at L = 64 pi.
4. Ensemble RMS against frame index (initial transient).

Usage (from the paper folder)::

    python utils/review_ks_data_check.py [--data-file PATH] [--out results/review/ks_data_check.json]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import review_common
from review_ks_solver import default_data_path, make_integrator


def spectral_derivative(field, order, wavenumbers):
    return np.real(
        np.fft.ifft((1j * wavenumbers) ** order * np.fft.fft(field, axis=-1), axis=-1)
    )


def relative_one_frame_error(integrate, frames, dt, n_substeps):
    errors = [
        np.sqrt(np.mean((integrate(frames[t], dt, n_substeps) - frames[t + 1]) ** 2))
        / np.sqrt(np.mean((frames[t + 1] - frames[t]) ** 2))
        for t in range(0, 40, 5)
    ]
    return {"median": float(np.median(errors)), "max": float(np.max(errors))}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-file", type=Path, default=None)
    parser.add_argument(
        "--out", type=Path, default=review_common.REVIEW_OUT / "ks_data_check.json"
    )
    args = parser.parse_args()
    data_file = args.data_file or default_data_path()
    source = np.load(data_file, mmap_mode="r")
    frames = np.asarray(source[0, 199:900], dtype=np.float64)
    n_space = frames.shape[1]
    report = {"data_file": data_file.name, "shape": list(source.shape)}

    # 1. Regression in grid-index units: a = -dt/h, b = -dt/h^2, c = -dt/h^4.
    window = frames[:61]
    wavenumbers = 2 * np.pi * np.fft.fftfreq(n_space, d=1.0)
    u_t = (-window[4:] + 8 * window[3:-1] - 8 * window[1:-3] + window[:-4]) / 12.0
    mid = window[2:-2]
    design = np.stack(
        [
            (mid * spectral_derivative(mid, 1, wavenumbers)).ravel(),
            spectral_derivative(mid, 2, wavenumbers).ravel(),
            spectral_derivative(mid, 4, wavenumbers).ravel(),
        ],
        axis=1,
    )
    coef, *_ = np.linalg.lstsq(design, u_t.ravel(), rcond=None)
    residual = u_t.ravel() - design @ coef
    r2 = 1 - np.sum(residual**2) / np.sum((u_t.ravel() - u_t.mean()) ** 2)
    a, b, c = coef
    h_ab, h_bc = a / b, np.sqrt(b / c)
    dt_frame = -a * h_ab
    report["regression"] = {
        "coefficients": coef.tolist(),
        "r2": float(r2),
        "h_from_a_over_b": float(h_ab),
        "h_from_sqrt_b_over_c": float(h_bc),
        "length_estimates": [float(n_space * h_ab), float(n_space * h_bc)],
        "dt_frame": float(dt_frame),
    }

    # 2. ETDRK4 re-integration.
    inferred_length = n_space * 0.5 * (h_ab + h_bc)
    integrate = make_integrator(inferred_length, n_space)
    report["etdrk4_inferred_length"] = {
        f"nsub_{n}": relative_one_frame_error(integrate, frames, dt_frame, n)
        for n in (10, 40, 160)
    }
    report["etdrk4_multi_frame"] = {}
    for n_frames in (1, 10, 50):
        predicted = integrate(frames[0], dt_frame * n_frames, 80 * n_frames)
        report["etdrk4_multi_frame"][str(n_frames)] = {
            "rms_error": float(np.sqrt(np.mean((predicted - frames[n_frames]) ** 2))),
            "data_rms": float(np.sqrt(np.mean(frames[n_frames] ** 2))),
        }
    report["etdrk4_candidate_lengths"] = {
        f"L={length:.4f},dt={dt}": relative_one_frame_error(
            make_integrator(length, n_space), frames, dt, 20
        )
        for length, dt in ((64 * np.pi, 0.25), (201.0, 0.24976))
    }

    # 3. Finite-time Lyapunov exponent (renormalise every time unit, 150 units).
    integrate = make_integrator(64 * np.pi, n_space)
    rng = np.random.default_rng(0)
    base = frames[0].copy()
    separation0 = 1e-8
    perturbed = base + separation0 * rng.standard_normal(n_space) / np.sqrt(n_space)
    log_growth = []
    for _ in range(150):
        base = integrate(base, 1.0, 8)
        perturbed = integrate(perturbed, 1.0, 8)
        distance = np.linalg.norm(perturbed - base)
        log_growth.append(np.log(distance / separation0))
        perturbed = base + (perturbed - base) * separation0 / distance
    lyapunov = float(np.mean(log_growth[25:]))
    report["lyapunov"] = {
        "lambda_max_per_time_unit": lyapunov,
        "lyapunov_time_frames": 1 / lyapunov / 0.25,
        "steps_100_in_lyapunov_times": 100 * 0.25 * lyapunov,
        "steps_500_in_lyapunov_times": 500 * 0.25 * lyapunov,
    }

    # 4. Initial transient: ensemble RMS over all trajectories.
    report["ensemble_rms_by_frame"] = {
        str(frame): float(np.sqrt(np.mean(np.asarray(source[:, frame]) ** 2)))
        for frame in (0, 50, 100, 150, 199, 500, 1000, 1799)
    }
    print(report)
    review_common.write_json(report, args.out)


if __name__ == "__main__":
    main()
