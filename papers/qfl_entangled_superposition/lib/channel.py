"""Superposition-coded uplink model (paper Sec. IV-A) and power allocation.

Notation follows the paper: ``nu_l`` is the power fraction of message ``l``
(``l = 1`` decoded first, highest power), ``u' = 2**(u/W) - 1`` the SINR
threshold for rate ``u``, ``gamma_bar`` the average SNR (linear) and
``chi ~ Exp(1)`` the Rayleigh small-scale fading.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

SCHEMES = ("superposition_coding", "single_message", "ideal")


def db_to_linear(value_db: float) -> float:
    """Convert decibels to a linear ratio."""
    return 10.0 ** (value_db / 10.0)


def message_thresholds(
    power_fractions: np.ndarray, avg_snr_linear: float, rate_threshold_sinr: float
) -> np.ndarray:
    """Fading threshold ``tau_l`` for decoding message ``l`` (paper Eq. 17).

    Message ``l`` is decoded after cancelling messages ``1..l-1`` and while
    treating messages ``l+1..L`` as interference. It succeeds iff
    ``chi >= tau_l`` with
    ``tau_l = (1 / gamma_bar) / (nu_l / u' - sum_{l' > l} nu_{l'})``.

    Parameters
    ----------
    power_fractions : numpy.ndarray
        ``nu`` of shape ``(L,)``, non-negative and summing to 1.
    avg_snr_linear : float
        Average SNR ``gamma_bar`` as a linear ratio.
    rate_threshold_sinr : float
        ``u'``.

    Returns
    -------
    numpy.ndarray
        ``tau`` of shape ``(L,)``.

    Raises
    ------
    ValueError
        If the allocation violates ``nu_l > u' * sum_{l' > l} nu_{l'}``, which
        makes message ``l`` undecodable, or does not sum to 1.
    """
    nu = np.asarray(power_fractions, dtype=np.float64)
    if np.any(nu < 0) or abs(nu.sum() - 1.0) > 1e-3:
        raise ValueError(f"Power fractions must be non-negative and sum to 1, got {nu}")
    tail = np.concatenate([np.cumsum(nu[::-1])[::-1][1:], [0.0]])
    margin = nu / rate_threshold_sinr - tail
    if np.any(margin <= 0):
        raise ValueError(
            f"Allocation {nu} violates nu_l > u' * sum_(l'>l) nu_l' for u'={rate_threshold_sinr}"
        )
    return (1.0 / avg_snr_linear) / margin


def decode_thresholds(
    scheme: str,
    num_layers: int,
    avg_snr_linear: float,
    rate_threshold_sinr: float,
    power_fractions: np.ndarray | None,
) -> np.ndarray:
    """Cumulative fading thresholds ``u_l`` such that device decodes ``1..l`` iff ``chi >= u_l``.

    Successive decoding needs messages ``1..l-1`` before ``l``, so
    ``u_l = max_{l' <= l} tau_{l'}`` (paper Eq. 19). The paper's Algorithm 2 uses
    ``u_l`` without defining it; this is the definition implied by Eq. 19.

    Parameters
    ----------
    scheme : str
        ``"superposition_coding"`` (eSQFL), ``"single_message"`` (Vanilla QFL:
        the whole parameter vector is one message at full power) or ``"ideal"``
        (every device always decodes everything; channel-free upper bound).
    num_layers : int
        Number of depth levels ``L``.
    avg_snr_linear : float
        Average SNR ``gamma_bar`` as a linear ratio.
    rate_threshold_sinr : float
        ``u'``.
    power_fractions : numpy.ndarray | None
        ``nu`` for ``"superposition_coding"``; ignored otherwise.

    Returns
    -------
    numpy.ndarray
        ``u`` of shape ``(L,)``, non-decreasing.

    Raises
    ------
    ValueError
        If the scheme is unknown or ``power_fractions`` is missing when needed.
    """
    if scheme == "ideal":
        return np.zeros(num_layers)
    if scheme == "single_message":
        # One message at full power: success iff chi >= u' / gamma_bar.
        return np.full(num_layers, rate_threshold_sinr / avg_snr_linear)
    if scheme == "superposition_coding":
        if power_fractions is None:
            raise ValueError("superposition_coding needs power_fractions")
        taus = message_thresholds(power_fractions, avg_snr_linear, rate_threshold_sinr)
        return np.maximum.accumulate(taus)
    raise ValueError(f"Unknown scheme '{scheme}'; use {SCHEMES}")


def decoding_probabilities(thresholds: np.ndarray) -> np.ndarray:
    """``p_l = Pr(chi >= u_l) = exp(-u_l)`` for ``chi ~ Exp(1)`` (paper Eqs. 18-19)."""
    return np.exp(-thresholds)


def sample_decoded_depths(
    thresholds: np.ndarray, num_devices: int, rng: np.random.Generator
) -> np.ndarray:
    """Draw fading per device and return how many messages each decodes.

    Parameters
    ----------
    thresholds : numpy.ndarray
        Cumulative thresholds ``u_l`` of shape ``(L,)``.
    num_devices : int
        Number of devices ``K``.
    rng : numpy.random.Generator
        Source of the ``Exp(1)`` fading draws.

    Returns
    -------
    numpy.ndarray
        Integer array ``(K,)`` with values in ``0..L``; device ``k`` belongs to
        ``X_l`` iff the value is at least ``l``.
    """
    fading = rng.exponential(1.0, size=num_devices)
    return (fading[:, None] >= thresholds[None, :]).sum(axis=1)


def power_allocation_objective(
    power_fractions: np.ndarray, avg_snr_linear: float, rate_threshold_sinr: float
) -> float:
    """Sum over depths of ``exp(2 tau_l)``, i.e. ``sum_l 1 / p_l^2`` with ``p_l = exp(-tau_l)``.

    This is the quantity the convergence bound (Eq. 30) is proportional to, and
    the form used in the proof of Corollary 1. Eq. 31 as printed has a minus sign
    inside the exponential, which would reward undecodable messages; this
    reproduction minimises the sign-corrected objective (logged as a paper
    inconsistency).
    """
    taus = message_thresholds(power_fractions, avg_snr_linear, rate_threshold_sinr)
    return float(np.exp(2.0 * taus).sum())


def solve_power_allocation(
    num_layers: int, avg_snr_linear: float, rate_threshold_sinr: float
) -> np.ndarray:
    """Minimise the sign-corrected Eq. 31 objective over feasible ``nu``.

    The paper does not name its solver. Uses SLSQP from several feasible starts
    and keeps the best result.

    Parameters
    ----------
    num_layers : int
        ``L`` (at least 2).
    avg_snr_linear : float
        Average SNR as a linear ratio.
    rate_threshold_sinr : float
        ``u'``.

    Returns
    -------
    numpy.ndarray
        Optimal ``nu`` of shape ``(L,)``.

    Raises
    ------
    RuntimeError
        If no start converges to a feasible point.
    """
    if num_layers < 2:
        raise ValueError("Power allocation needs at least two layers")
    margin_floor = 1e-6

    def margins(nu: np.ndarray) -> np.ndarray:
        tail = np.concatenate([np.cumsum(nu[::-1])[::-1][1:], [0.0]])
        return nu / rate_threshold_sinr - tail - margin_floor

    def objective(nu: np.ndarray) -> float:
        taus = (1.0 / avg_snr_linear) / np.maximum(margins(nu) + margin_floor, 1e-9)
        return float(np.exp(2.0 * np.minimum(taus, 50.0)).sum())

    best_nu, best_value = None, np.inf
    for ratio in (3.0, 6.0, 10.0, 20.0):
        # Geometric start nu_l proportional to ratio^-(l): feasible when ratio > u'.
        start = ratio ** (-np.arange(num_layers, dtype=np.float64))
        start = start / start.sum()
        if np.any(margins(start) <= 0):
            continue
        result = minimize(
            objective,
            start,
            method="SLSQP",
            bounds=[(0.0, 1.0)] * num_layers,
            constraints=[
                {"type": "eq", "fun": lambda nu: nu.sum() - 1.0},
                {"type": "ineq", "fun": margins},
            ],
            options={"maxiter": 500, "ftol": 1e-12},
        )
        if (
            result.success
            and np.all(margins(result.x) > -1e-9)
            and result.fun < best_value
        ):
            best_nu, best_value = result.x, result.fun
    if best_nu is None:
        raise RuntimeError(
            "No feasible power allocation found; increase SNR or lower u'"
        )
    return best_nu / best_nu.sum()
