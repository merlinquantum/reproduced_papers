"""Exact evaluation metrics for a model distribution over the ``2**n`` basis states."""

from __future__ import annotations

import numpy as np

from .data import Target
from .mmd import MixtureOfGaussiansMMD

_TINY = 1e-300


def kl_divergence(target: np.ndarray, model: np.ndarray) -> float:
    """``KL(pi || p) = sum pi ln(pi / p)`` (paper Eq. A10), with ``p`` clipped away from 0."""
    support = target > 0
    return float(
        np.sum(
            target[support]
            * np.log(target[support] / np.maximum(model[support], _TINY))
        )
    )


def total_variation(target: np.ndarray, model: np.ndarray) -> float:
    return float(0.5 * np.abs(target - model).sum())


def evaluate_distribution(
    model: np.ndarray, target: Target, mmd: MixtureOfGaussiansMMD
) -> dict[str, float]:
    """Metrics of one model distribution against the exact target and the training data.

    Returns
    -------
    dict
        ``mmd_to_target`` (exact ``pi``), ``mmd_to_training`` (loss the QCBM minimizes),
        ``kl_target_to_model``, ``kl_model_to_target``, ``total_variation`` and, for
        Bars-and-Stripes, ``valid_rate`` (probability mass on bars and stripes).
    """
    metrics = {
        "mmd_to_target": mmd.loss(model, target.distribution),
        "mmd_to_training": mmd.loss(model, target.training_distribution),
        "kl_target_to_model": kl_divergence(target.distribution, model),
        "kl_model_to_target": kl_divergence(model, target.distribution),
        "total_variation": total_variation(target.distribution, model),
    }
    if target.valid_mask is not None:
        metrics["valid_rate"] = float(model[target.valid_mask].sum())
    return metrics
