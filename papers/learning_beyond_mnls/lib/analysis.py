"""Statistics and numerical helpers shared by the experiments.

* Confidence intervals for means and log-log slopes (pass rules in the README,
  Reproduction Scope).
* Sup-norm estimates of Fourier series in the S1 basis: exact values on a
  regular grid by inverse FFT, refined by local optimisation from the best grid
  points. The result is a lower bound on the true sup and is flagged as such.
"""

from __future__ import annotations

import numpy as np
from scipy import optimize, stats


def mean_ci(values, confidence: float = 0.95) -> dict:
    """Sample mean with a Student-t confidence interval and standard error."""
    values = np.asarray(values, dtype=np.float64)
    n = values.size
    mean = float(values.mean())
    if n < 2:
        return {
            "n": int(n),
            "mean": mean,
            "se": float("nan"),
            "ci_low": float("nan"),
            "ci_high": float("nan"),
        }
    se = float(values.std(ddof=1) / np.sqrt(n))
    half = float(stats.t.ppf(0.5 + confidence / 2, n - 1) * se)
    return {
        "n": int(n),
        "mean": mean,
        "se": se,
        "ci_low": mean - half,
        "ci_high": mean + half,
        "std": float(values.std(ddof=1)),
    }


def loglog_slope(x, y, confidence: float = 0.95) -> dict:
    """Least-squares slope of log y against log x with a t confidence interval."""
    log_x = np.log(np.asarray(x, dtype=np.float64))
    log_y = np.log(np.asarray(y, dtype=np.float64))
    fit = stats.linregress(log_x, log_y)
    dof = log_x.size - 2
    half = (
        float(stats.t.ppf(0.5 + confidence / 2, dof) * fit.stderr)
        if dof > 0
        else float("nan")
    )
    return {
        "slope": float(fit.slope),
        "intercept": float(fit.intercept),
        "se": float(fit.stderr),
        "ci_low": float(fit.slope) - half,
        "ci_high": float(fit.slope) + half,
        "n_points": int(log_x.size),
    }


def linear_slope(x, y, confidence: float = 0.95) -> dict:
    """Least-squares slope of y against x with a t confidence interval (for log y vs n)."""
    fit = stats.linregress(
        np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    )
    dof = len(x) - 2
    half = (
        float(stats.t.ppf(0.5 + confidence / 2, dof) * fit.stderr)
        if dof > 0
        else float("nan")
    )
    return {
        "slope": float(fit.slope),
        "intercept": float(fit.intercept),
        "se": float(fit.stderr),
        "ci_low": float(fit.slope) - half,
        "ci_high": float(fit.slope) + half,
        "n_points": int(len(x)),
    }


def _complex_coefficients(omegas: np.ndarray, beta: np.ndarray, include_constant: bool):
    """Map S1 weights to complex coefficients C_omega with f = Re sum_omega C_omega e^{i omega x}."""
    p = omegas.shape[0]
    offset = int(include_constant)
    constant = beta[0] / np.sqrt(p) if include_constant else 0.0
    cos_weights = beta[offset : offset + p]
    sin_weights = beta[offset + p : offset + 2 * p]
    # a cos(t) + b sin(t) = Re[(a - i b) e^{i t}]
    return (cos_weights - 1j * sin_weights) / np.sqrt(p), constant


def fourier_grid_values(
    omegas: np.ndarray, beta: np.ndarray, include_constant: bool, grid_size: int
) -> np.ndarray:
    """Exact values of f = beta^T phi(x) on the grid x = 2 pi k / G, k in {0..G-1}^d.

    Uses an inverse FFT, so cost is O(G^d log G^d) regardless of p.

    Raises
    ------
    ValueError
        If ``grid_size`` <= 2 max|omega| (frequencies would alias).
    """
    d = omegas.shape[1]
    if grid_size <= 2 * int(np.max(np.abs(omegas))):
        raise ValueError("grid_size must exceed 2 max|omega| to avoid aliasing")
    coefficients, constant = _complex_coefficients(omegas, beta, include_constant)
    spectrum = np.zeros((grid_size,) * d, dtype=np.complex128)
    np.add.at(spectrum, tuple((omegas % grid_size).T), coefficients)
    values = np.real(np.fft.ifftn(spectrum)) * grid_size**d
    return values + constant


def fourier_values(
    X: np.ndarray, omegas: np.ndarray, beta: np.ndarray, include_constant: bool
) -> np.ndarray:
    """Direct evaluation of f = beta^T phi(x) at points X ``(K, d)``, in row chunks."""
    coefficients, constant = _complex_coefficients(omegas, beta, include_constant)
    frequencies = omegas.T.astype(np.float64)
    chunk = max(1, 4_000_000 // max(1, omegas.shape[0]))
    values = np.empty(X.shape[0])
    for start in range(0, X.shape[0], chunk):
        block = X[start : start + chunk]
        values[start : start + chunk] = np.real(
            np.exp(1j * (block @ frequencies)) @ coefficients
        )
    return values + constant


def estimate_sup_abs(
    omegas: np.ndarray,
    beta: np.ndarray,
    include_constant: bool,
    grid_size: int,
    n_refine: int,
) -> dict:
    """Lower bound on sup_x |f(x)|: FFT grid maximum, then local refinement.

    Parameters
    ----------
    grid_size : int
        Points per dimension of the FFT grid.
    n_refine : int
        Number of best grid points refined with L-BFGS-B on -|f|.

    Returns
    -------
    dict
        ``grid_max`` and ``refined_max`` (both lower bounds on the sup), and
        ``is_lower_bound`` = True.
    """
    d = omegas.shape[1]
    values = np.abs(fourier_grid_values(omegas, beta, include_constant, grid_size))
    flat = values.ravel()
    best = np.argsort(flat)[::-1][:n_refine]
    grid_max = float(flat[best[0]])
    refined = grid_max
    step = 2 * np.pi / grid_size
    for index in best:
        start = np.array(np.unravel_index(index, values.shape), dtype=np.float64) * step
        result = optimize.minimize(
            lambda x: (
                -abs(fourier_values(x[None, :], omegas, beta, include_constant)[0])
            ),
            start,
            method="L-BFGS-B",
            bounds=[(s - step, s + step) for s in start],
        )
        refined = max(refined, float(-result.fun))
    return {
        "grid_max": grid_max,
        "refined_max": refined,
        "grid_size": int(grid_size),
        "dimension": int(d),
        "is_lower_bound": True,
    }
