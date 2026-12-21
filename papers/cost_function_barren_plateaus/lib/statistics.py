"""Small statistical helpers: variance with bootstrap CI, binomial CI, scaling fits."""

from __future__ import annotations

import math

import numpy as np


def summarize_gradients(
    gradients: np.ndarray, rng: np.random.Generator, n_bootstrap: int
) -> dict[str, float]:
    """Mean, its standard error, sample variance and a bootstrap 95% CI of the variance.

    Parameters
    ----------
    gradients : numpy.ndarray
        One gradient value per random circuit, shape ``(samples,)``.
    rng : numpy.random.Generator
        Source of bootstrap resamples.
    n_bootstrap : int
        Number of bootstrap resamples (percentile interval).
    """
    values = np.asarray(gradients, dtype=float)
    if values.ndim != 1 or values.size < 2:
        raise ValueError("Need at least two gradient samples")
    variance = float(np.var(values, ddof=1))
    resample_indices = rng.integers(0, values.size, size=(n_bootstrap, values.size))
    bootstrap_variances = np.var(values[resample_indices], axis=1, ddof=1)
    low, high = np.percentile(bootstrap_variances, [2.5, 97.5])
    return {
        "mean": float(values.mean()),
        "mean_standard_error": float(values.std(ddof=1) / math.sqrt(values.size)),
        "variance": variance,
        "variance_ci_low": float(low),
        "variance_ci_high": float(high),
        "second_moment": float(np.mean(values**2)),
    }


def wilson_interval(
    successes: int, trials: int, z: float = 1.96
) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion."""
    if trials <= 0:
        raise ValueError("trials must be positive")
    proportion = successes / trials
    denominator = 1.0 + z**2 / trials
    centre = (proportion + z**2 / (2 * trials)) / denominator
    half_width = (
        z
        * math.sqrt(proportion * (1 - proportion) / trials + z**2 / (4 * trials**2))
        / denominator
    )
    return max(0.0, centre - half_width), min(1.0, centre + half_width)


def fit_log_linear(x: np.ndarray, y: np.ndarray) -> dict[str, float]:
    """Fit ``log10(y) = slope * x + intercept`` (exponential decay in x)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    log_y = np.log10(y)
    slope, intercept = np.polyfit(x, log_y, 1)
    return {
        "slope": float(slope),
        "intercept": float(intercept),
        "r_squared": _r_squared(log_y, slope * x + intercept),
    }


def fit_log_log(x: np.ndarray, y: np.ndarray) -> dict[str, float]:
    """Fit ``log10(y) = exponent * log10(x) + intercept`` (power law in x)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    log_x, log_y = np.log10(x), np.log10(y)
    exponent, intercept = np.polyfit(log_x, log_y, 1)
    return {
        "exponent": float(exponent),
        "intercept": float(intercept),
        "r_squared": _r_squared(log_y, exponent * log_x + intercept),
    }


def _r_squared(observed: np.ndarray, fitted: np.ndarray) -> float:
    residual = float(np.sum((observed - fitted) ** 2))
    total = float(np.sum((observed - observed.mean()) ** 2))
    return 1.0 - residual / total if total > 0 else float("nan")
