"""Direct multi-horizon readouts shared by KQRC-RM and every classical baseline.

The paper's KQRC-RM readout is RBF kernel ridge regression (Eqs. 11-13, Fig. 1):
beta = (K + lambda I)^-1 y, y_hat = k_test^T beta. The paper gives neither gamma,
lambda nor the window length L, and no multi-step strategy. Declared choices
(LOG.md, Phase 2 "Forecast protocol"):

* direct forecasting: one regressor per horizon h = 1..H maps the feature vector at
  hour t to the target at t + h; training pairs use only hours inside the training
  window (t + h <= origin);
* hyperparameters (L, gamma, lambda) selected by the closed-form leave-one-out (LOO)
  error averaged over horizons, on training pairs only;
* gamma = factor / (feature dimension x mean feature variance), so the grid is scale-free.

The same function serves KQRC-RM, ESN-KRR and the no-reservoir RBF-KRR control, so the
readout family, grid and selection budget are matched by construction.
"""

from __future__ import annotations

import itertools

import numpy as np


def stack_window(features: np.ndarray, length: int) -> np.ndarray:
    """Stack ``[f_{t-L+1}, ..., f_t]`` per hour; rows before ``L - 1`` are NaN.

    Parameters
    ----------
    features : numpy.ndarray
        Per-hour feature vectors, shape ``(T, F)``.
    length : int
        Window length L >= 1.
    """
    T, F = features.shape
    stacked = np.full((T, F * length), np.nan)
    for t in range(length - 1, T):
        stacked[t] = features[t - length + 1 : t + 1].reshape(-1)
    return stacked


def rbf_kernel(A: np.ndarray, B: np.ndarray, gamma: float) -> np.ndarray:
    """exp(-gamma ||a - b||^2)."""
    sq = (A**2).sum(1)[:, None] + (B**2).sum(1)[None, :] - 2.0 * A @ B.T
    return np.exp(-gamma * np.maximum(sq, 0.0))


def _loo_errors(K: np.ndarray, y: np.ndarray, lam: float) -> np.ndarray:
    """Closed-form LOO residuals of kernel ridge regression with an intercept-free model."""
    n = K.shape[0]
    H = K @ np.linalg.solve(K + lam * np.eye(n), np.eye(n))
    residual = y - H @ y
    return residual / np.maximum(1.0 - np.diag(H), 1e-12)


def _training_pairs(window_start: int, origin: int, horizon: int, length: int):
    """Hours t with a full feature window and a target t + h inside the training window."""
    first = window_start + length - 1
    return np.arange(first, origin - horizon + 1)


def fit_predict_direct(
    features: np.ndarray,
    targets: np.ndarray,
    window_start: int,
    origin: int,
    horizons: int,
    grid: dict,
    kernel: str = "rbf",
) -> dict:
    """Select (L, gamma, lambda) by LOO, then forecast ``origin + 1 .. origin + H``.

    Parameters
    ----------
    features : numpy.ndarray
        Per-hour features, shape ``(T, F)`` (only hours ``<= origin`` are used).
    targets : numpy.ndarray
        Scaled target series, shape ``(T,)``.
    window_start, origin : int
        First and last hour of the training window.
    horizons : int
        Number of forecast hours H.
    grid : dict
        ``window_lengths`` (list of L), ``lambdas`` and, for ``kernel="rbf"``,
        ``gamma_factors``.
    kernel : str
        ``"rbf"`` (kernel ridge) or ``"linear"`` (ridge with intercept).

    Returns
    -------
    dict
        ``predictions`` (H,), ``selected`` hyperparameters and ``loo_mse``.

    Raises
    ------
    ValueError
        If a horizon has fewer than 2 training pairs for every window length.
    """
    if np.isnan(features[: origin + 1][window_start:]).any():
        raise ValueError("features contain NaN inside the training window")
    gamma_factors = grid["gamma_factors"] if kernel == "rbf" else [None]
    best = None
    for length, factor, lam in itertools.product(
        grid["window_lengths"], gamma_factors, grid["lambdas"]
    ):
        stacked = stack_window(features[: origin + 1], length)
        errors = []
        for h in range(1, horizons + 1):
            rows = _training_pairs(window_start, origin, h, length)
            if rows.size < 2:
                break
            X, y = stacked[rows], targets[rows + h]
            if kernel == "rbf":
                gamma = factor / (X.shape[1] * max(X.var(0).mean(), 1e-12))
                K = rbf_kernel(X, X, gamma)
            else:
                Xc = np.hstack([X, np.ones((X.shape[0], 1))])
                K = Xc @ Xc.T
            errors.append(np.mean(_loo_errors(K, y, lam) ** 2))
        if len(errors) < horizons:
            continue
        score = float(np.mean(errors))
        if best is None or score < best[0]:
            best = (score, length, factor, lam)
    if best is None:
        raise ValueError(
            "no window length leaves >= 2 training pairs for every horizon"
        )
    score, length, factor, lam = best
    stacked = stack_window(features[: origin + 1], length)
    predictions = np.empty(horizons)
    for h in range(1, horizons + 1):
        rows = _training_pairs(window_start, origin, h, length)
        X, y = stacked[rows], targets[rows + h]
        x0 = stacked[origin][None, :]
        if kernel == "rbf":
            gamma = factor / (X.shape[1] * max(X.var(0).mean(), 1e-12))
            alpha = np.linalg.solve(
                rbf_kernel(X, X, gamma) + lam * np.eye(len(rows)), y
            )
            predictions[h - 1] = (rbf_kernel(x0, X, gamma) @ alpha)[0]
        else:
            Xc = np.hstack([X, np.ones((X.shape[0], 1))])
            alpha = np.linalg.solve(Xc @ Xc.T + lam * np.eye(len(rows)), y)
            predictions[h - 1] = (np.hstack([x0, [[1.0]]]) @ Xc.T @ alpha)[0]
    return {
        "predictions": predictions,
        "selected": {
            "window_length": int(length),
            "gamma_factor": factor,
            "lambda": float(lam),
        },
        "loo_mse": score,
    }


def mae(prediction: np.ndarray, target: np.ndarray) -> float:
    return float(np.mean(np.abs(np.asarray(prediction) - np.asarray(target))))


def mse(prediction: np.ndarray, target: np.ndarray) -> float:
    return float(np.mean((np.asarray(prediction) - np.asarray(target)) ** 2))
