"""Autoregressive rollout evaluation for KS (metrics from the Fair Baseline Plan).

The released code does not contain the computation behind the paper's
percentages (LOG.md D14), so the metrics are defined here explicitly. All are
computed per test trajectory over a rollout of ``horizon`` steps that starts
from the ground-truth state ``u_{t_start-1}``:

* ``mse_first_k`` — mean squared field error over the first ``k`` steps
  (paper: "MSE of the predicted fields over the first 100 steps");
* ``mse_full`` — same over the full horizon;
* ``spectrum_log_mse`` — mean over wavenumbers ``k = 1 … N/2`` of
  ``(log10 Ē_pred(k) − log10 Ē_true(k))²``, with ``Ē`` the time-averaged
  ``|FFT(u)|² / N²``; ``spectrum_mse`` — same without logs;
* ``pdf_js`` / ``pdf_w1`` — Jensen–Shannon divergence and Wasserstein-1 distance
  between value histograms of the rollout and of the ground truth;
* ``tail_prob_abs_error`` — ``|P_pred(|u| > τ) − P_true(|u| > τ)|`` (paper: |u| > 4);
* ``autocorr_rel_error`` — ``E_r = ‖C_true − C_pred‖₂ / ‖C_true‖₂`` with ``C``
  the S9 autocorrelation of each spatial point, averaged over space.

A rollout producing non-finite values is flagged ``diverged`` and excluded from
the metric means (the count of diverged trajectories is reported).
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import torch

from .priors import jensen_shannon

logger = logging.getLogger(__name__)


@torch.no_grad()
def autoregressive_rollout(
    model: torch.nn.Module,
    initial_state: np.ndarray,
    horizon: int,
    device: torch.device,
) -> np.ndarray:
    """Roll the predictor out for ``horizon`` steps (one frame in, one frame out).

    Parameters
    ----------
    model : torch.nn.Module
        Predictor returning ``(prediction, reconstruction)``.
    initial_state : numpy.ndarray
        Shape ``(n_space,)``.
    horizon : int
        Number of predicted frames.
    device : torch.device
        Compute device.

    Returns
    -------
    numpy.ndarray
        Predictions ``(horizon, n_space)`` in float64.
    """
    model.eval()
    current = torch.as_tensor(
        initial_state, dtype=torch.float32, device=device
    ).unsqueeze(0)
    frames = []
    for _ in range(horizon):
        current = model(current)[0]
        frames.append(current.squeeze(0).cpu().double().numpy())
    return np.stack(frames)


def time_averaged_spectrum(field: np.ndarray) -> np.ndarray:
    """Time-averaged 1D energy spectrum ``|FFT(u)|² / N²`` for k = 0 … N/2."""
    n_space = field.shape[-1]
    return np.mean(np.abs(np.fft.rfft(field, axis=-1)) ** 2, axis=0) / n_space**2


def autocorrelation(field: np.ndarray, max_lag: int) -> np.ndarray:
    """S9 autocorrelation ``C(k)`` per spatial point, averaged over space.

    Parameters
    ----------
    field : numpy.ndarray
        ``(n_time, n_space)``.
    max_lag : int
        Number of lags (``k = 0 … max_lag-1``).
    """
    centred = field - field.mean(axis=0, keepdims=True)
    denominator = np.sum(centred**2, axis=0)
    denominator = np.where(denominator > 0, denominator, np.nan)
    lags = [
        np.sum(centred[: field.shape[0] - k] * centred[k:], axis=0) / denominator
        for k in range(max_lag)
    ]
    return np.nanmean(np.stack(lags), axis=1)


def _histogram(values: np.ndarray, edges: np.ndarray) -> np.ndarray:
    counts, _ = np.histogram(np.clip(values.ravel(), edges[0], edges[-1]), bins=edges)
    return counts / counts.sum()


def trajectory_metrics(
    prediction: np.ndarray, truth: np.ndarray, eval_cfg: dict, pdf_edges: np.ndarray
) -> dict[str, Any]:
    """All metrics for one rollout (both arrays ``(horizon, n_space)``)."""
    if not np.all(np.isfinite(prediction)):
        return {"diverged": True}
    first_k = int(eval_cfg["mse_first_steps"])
    spectrum_pred = time_averaged_spectrum(prediction)[1:]
    spectrum_true = time_averaged_spectrum(truth)[1:]
    floor = 1e-30
    hist_pred = _histogram(prediction, pdf_edges)
    hist_true = _histogram(truth, pdf_edges)
    bin_width = float(pdf_edges[1] - pdf_edges[0])
    tail = float(eval_cfg["tail_threshold"])
    max_lag = int(eval_cfg["autocorr_max_lag"])
    corr_pred, corr_true = (
        autocorrelation(prediction, max_lag),
        autocorrelation(truth, max_lag),
    )
    return {
        "diverged": False,
        "mse_first_k": float(np.mean((prediction[:first_k] - truth[:first_k]) ** 2)),
        "mse_full": float(np.mean((prediction - truth) ** 2)),
        "spectrum_log_mse": float(
            np.mean(
                (np.log10(spectrum_pred + floor) - np.log10(spectrum_true + floor)) ** 2
            )
        ),
        "spectrum_mse": float(np.mean((spectrum_pred - spectrum_true) ** 2)),
        "pdf_js": jensen_shannon(hist_pred + 1e-15, hist_true + 1e-15),
        "pdf_w1": float(
            np.sum(np.abs(np.cumsum(hist_pred) - np.cumsum(hist_true))) * bin_width
        ),
        "tail_prob_abs_error": float(
            abs(np.mean(np.abs(prediction) > tail) - np.mean(np.abs(truth) > tail))
        ),
        "autocorr_rel_error": float(
            np.linalg.norm(corr_true - corr_pred) / np.linalg.norm(corr_true)
        ),
    }


def evaluate_rollouts(
    model: torch.nn.Module,
    trajectories: np.ndarray,
    eval_cfg: dict,
    device: torch.device,
    split: str,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Evaluate rollouts on every trajectory of a split.

    Parameters
    ----------
    model : torch.nn.Module
        Trained predictor.
    trajectories : numpy.ndarray
        ``(n_traj, n_time, n_space)`` with index 0 = ``u_{t_start-1}``.
    eval_cfg : dict
        ``evaluation`` section (``horizon``, ``mse_first_steps``,
        ``tail_threshold``, ``autocorr_max_lag``, ``pdf_range``, ``pdf_bins``,
        ``max_trajectories``).
    device : torch.device
        Compute device.
    split : str
        Split name for logging.

    Returns
    -------
    tuple
        Aggregated metrics (mean, std, n per metric, per-trajectory values) and
        pooled curves (mean spectra, PDFs, autocorrelations) for plotting.
    """
    horizon = int(eval_cfg["horizon"])
    if horizon > trajectories.shape[1] - 1:
        raise ValueError(
            f"evaluation.horizon={horizon} exceeds the {trajectories.shape[1] - 1} available target frames"
        )
    n_eval = min(int(eval_cfg["max_trajectories"]), trajectories.shape[0])
    pdf_edges = np.linspace(*eval_cfg["pdf_range"], int(eval_cfg["pdf_bins"]) + 1)
    max_lag = int(eval_cfg["autocorr_max_lag"])

    logger.info(
        "EVALUATION_STARTED | split=%s | trajectories=%d | horizon=%d",
        split,
        n_eval,
        horizon,
    )
    per_trajectory, predictions, truths = [], [], []
    for index in range(n_eval):
        truth = trajectories[index, 1 : horizon + 1].astype(np.float64)
        prediction = autoregressive_rollout(
            model, trajectories[index, 0], horizon, device
        )
        per_trajectory.append(
            trajectory_metrics(prediction, truth, eval_cfg, pdf_edges)
        )
        predictions.append(prediction)
        truths.append(truth)

    finite = [m for m in per_trajectory if not m["diverged"]]
    names = [key for key in finite[0] if key != "diverged"] if finite else []
    summary: dict[str, Any] = {
        "split": split,
        "n_trajectories": n_eval,
        "n_diverged": n_eval - len(finite),
        "horizon": horizon,
    }
    for name in names:
        values = np.array([m[name] for m in finite])
        summary[name] = {
            "mean": float(values.mean()),
            "std": float(values.std(ddof=1)) if values.size > 1 else 0.0,
            "n": int(values.size),
        }
    summary["per_trajectory"] = per_trajectory

    stacked_pred, stacked_true = np.stack(predictions), np.stack(truths)
    finite_mask = np.all(np.isfinite(stacked_pred), axis=(1, 2))
    curves = {
        "pdf_edges": pdf_edges,
        "pdf_true": _histogram(stacked_true, pdf_edges),
        "spectrum_true": np.mean(
            [time_averaged_spectrum(t) for t in stacked_true], axis=0
        ),
        "autocorr_true": np.mean(
            [autocorrelation(t, max_lag) for t in stacked_true], axis=0
        ),
        "example_prediction": stacked_pred[0].astype(np.float32),
        "example_truth": stacked_true[0].astype(np.float32),
    }
    if finite_mask.any():
        curves["pdf_pred"] = _histogram(stacked_pred[finite_mask], pdf_edges)
        curves["spectrum_pred"] = np.mean(
            [time_averaged_spectrum(p) for p in stacked_pred[finite_mask]], axis=0
        )
        curves["autocorr_pred"] = np.mean(
            [autocorrelation(p, max_lag) for p in stacked_pred[finite_mask]], axis=0
        )

    headline = summary.get("mse_first_k", {}).get("mean", float("nan"))
    logger.info(
        "EVALUATION_COMPLETED | split=%s | mse_first_%d=%.6e | spectrum_log_mse=%.4e | pdf_js=%.4e | diverged=%d/%d",
        split,
        int(eval_cfg["mse_first_steps"]),
        headline,
        summary.get("spectrum_log_mse", {}).get("mean", float("nan")),
        summary.get("pdf_js", {}).get("mean", float("nan")),
        summary["n_diverged"],
        n_eval,
    )
    return summary, curves
