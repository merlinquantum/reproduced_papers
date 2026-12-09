"""LEO satellite uplink with superposition coding and successive decoding.

Paper Sec. III-C/D: device ``n`` superposes message 1 (pole) with power
``P_1 = lambda P`` and message 2 (angle) with ``P_2 = (1 - lambda) P``
(Eqs. 14, 18). The satellite decodes message 1 treating message 2 as noise,
then message 2 after cancelling message 1 (Eq. 17). Message ``i`` counts only
if it and every earlier message clear the rate threshold (Eq. 20).

Channel scale (LOG.md gaps 5-6): with the stated constants, the paper's SNR
``gamma_bar = P / sigma^2`` (Eq. 22) cannot be a pre-path-loss SNR, since the
free-space gain at 600 km is about 1.6e-17 and nothing would decode. We read
``gamma_bar`` as the mean *received* SNR, so device ``n`` sees
``gamma_n = gamma_bar * delta_n`` with Rayleigh power ``delta_n ~ Exp(1)``
(Eq. 15). Two decoding thresholds are supported:

- ``literal``: ``(W / N) log2(1 + SINR) >= u`` with the stated W, u and the
  bandwidth split equally over the ``N`` devices (Sec. III-A);
- ``normalized``: ``log2(1 + SINR) >= u'`` (the parent papers' convention).
"""

from __future__ import annotations

import logging
import math

import numpy as np

logger = logging.getLogger(__name__)

SPEED_OF_LIGHT = 299_792_458.0
_FADING_STREAM = 7919  # fixed sub-stream id: fading draws depend on the seed only


def db_to_linear(value_db: float) -> float:
    """Convert decibels to a linear power ratio."""
    return 10.0 ** (value_db / 10.0)


def free_space_gain(channel_cfg: dict) -> float:
    """Return ``Gs Gn (c / (4 pi fc d))^2`` at ``d = h`` (Eq. 15 without fading).

    Reported for documentation only (LOG.md gap 5); the simulation uses the
    mean received SNR directly.
    """
    wavelength_ratio = SPEED_OF_LIGHT / (
        4
        * math.pi
        * channel_cfg["center_frequency_hz"]
        * channel_cfg["satellite_altitude_m"]
    )
    return (
        channel_cfg["satellite_antenna_gain"]
        * channel_cfg["device_antenna_gain"]
        * wavelength_ratio**2
    )


def sinr_threshold(channel_cfg: dict, num_devices: int) -> float:
    """Return the SINR a message needs to be decoded (Eqs. 19-20).

    Parameters
    ----------
    channel_cfg : dict
        ``channel`` section.
    num_devices : int
        Devices sharing the bandwidth equally (``literal`` mode).

    Returns
    -------
    float
        ``2^(u N / W) - 1`` (literal) or ``2^(u') - 1`` (normalized).

    Raises
    ------
    ValueError
        If ``threshold_mode`` is unknown.
    """
    mode = channel_cfg["threshold_mode"]
    if mode == "literal":
        per_device_bandwidth = channel_cfg["bandwidth_hz"] / num_devices
        return 2.0 ** (channel_cfg["code_rate_bps"] / per_device_bandwidth) - 1.0
    if mode == "normalized":
        return 2.0 ** channel_cfg["normalized_rate"] - 1.0
    raise ValueError(f"Unknown threshold_mode '{mode}'; use 'literal' or 'normalized'")


def decode_probabilities(
    power_split: float, mean_snr: float, threshold: float
) -> tuple[float, float]:
    """Return ``(P[message 1 decoded], P[messages 1 and 2 decoded])``.

    With ``gamma = mean_snr * delta`` and ``delta ~ Exp(1)``, message 1 needs
    ``delta >= threshold / (mean_snr (lambda - (1 - lambda) threshold))`` and
    message 2 additionally ``delta >= threshold / (mean_snr (1 - lambda))``.
    """
    lam = power_split
    margin = lam - (1 - lam) * threshold
    if margin <= 0 or lam >= 1:
        p_first = math.exp(-threshold / (mean_snr * margin)) if margin > 0 else 0.0
        return p_first, 0.0
    need_first = threshold / (mean_snr * margin)
    need_second = threshold / (mean_snr * (1 - lam))
    return math.exp(-need_first), math.exp(-max(need_first, need_second))


def choose_power_split(channel_cfg: dict, mean_snr: float, threshold: float) -> float:
    """Return the share ``lambda`` of the power on message 1.

    ``fixed`` returns ``power_split_value``. ``min_expected_failures`` picks
    ``lambda`` in ``(0.5, 1)`` on a 0.001 grid minimising the expected number of
    undecoded messages, ``(1 - p_1) + (1 - p_12)``. This follows the intent of
    SlimFL [11] Prop. 1 (minimise decoding failures, ``lambda > 0.5``); its
    printed closed form did not survive text extraction, so we minimise
    numerically.
    """
    rule = channel_cfg["power_split"]
    if rule == "fixed":
        value = float(channel_cfg["power_split_value"])
        if not 0.0 < value < 1.0:
            raise ValueError("power_split_value must lie in (0, 1)")
        return value
    if rule == "min_expected_failures":
        grid = np.round(np.arange(0.501, 1.0, 0.001), 3)
        failures = [
            2 - sum(decode_probabilities(lam, mean_snr, threshold)) for lam in grid
        ]
        return float(grid[int(np.argmin(failures))])
    raise ValueError(
        f"Unknown power_split '{rule}'; use 'fixed' or 'min_expected_failures'"
    )


class UplinkChannel:
    """Per-round decoding outcomes for every device and message.

    Fading draws depend only on the seed, so every method run with the same
    seed faces the same channel realisations (paired comparison).

    Parameters
    ----------
    channel_cfg : dict
        ``channel`` section.
    scheme : str
        ``"sc_sd"`` (one message per parameter group) or ``"single_message"``.
    num_groups : int
        Parameter groups of the model (messages for ``sc_sd``).
    num_devices, rounds, seed : int
        Run dimensions and seed.

    Raises
    ------
    ValueError
        If the channel kind or scheme is unknown, or ``sc_sd`` is used with a
        model that does not have exactly two groups.
    """

    def __init__(
        self,
        channel_cfg: dict,
        scheme: str,
        num_groups: int,
        num_devices: int,
        rounds: int,
        seed: int,
    ):
        self.kind = channel_cfg["kind"]
        self.scheme = scheme
        self.num_groups = num_groups
        if self.kind not in ("rayleigh", "ideal"):
            raise ValueError(
                f"Unknown channel.kind '{self.kind}'; use 'rayleigh' or 'ideal'"
            )
        if scheme not in ("sc_sd", "single_message"):
            raise ValueError(f"UplinkChannel does not handle scheme '{scheme}'")
        if scheme == "sc_sd" and num_groups != 2:
            raise ValueError(
                f"sc_sd needs a model with 2 parameter groups, got {num_groups}"
            )
        self.mean_snr = db_to_linear(channel_cfg["avg_snr_db"])
        self.threshold = sinr_threshold(channel_cfg, num_devices)
        self.power_split = (
            choose_power_split(channel_cfg, self.mean_snr, self.threshold)
            if scheme == "sc_sd"
            else 1.0
        )
        rng = np.random.default_rng([seed, _FADING_STREAM])
        self.fading = rng.exponential(1.0, size=(rounds, num_devices))
        if scheme == "sc_sd":
            p_first, p_both = decode_probabilities(
                self.power_split, self.mean_snr, self.threshold
            )
        else:
            p_first = p_both = math.exp(-self.threshold / self.mean_snr)
        self.summary = {
            "kind": self.kind,
            "scheme": scheme,
            "avg_snr_db": channel_cfg["avg_snr_db"],
            "threshold_mode": channel_cfg["threshold_mode"],
            "sinr_threshold": self.threshold,
            "power_split_message1": self.power_split,
            "expected_decode_probability_message1": 1.0
            if self.kind == "ideal"
            else p_first,
            "expected_decode_probability_all_messages": 1.0
            if self.kind == "ideal"
            else p_both,
            "free_space_gain_at_altitude": free_space_gain(channel_cfg),
        }
        logger.info("CHANNEL_READY | %s", self.summary)

    def decoded(self, round_index: int) -> np.ndarray:
        """Return a boolean array ``(num_devices, num_groups)`` for one round.

        Entry ``[n, i]`` is ``c_{n,i}`` of Eq. 20: group ``i`` of device ``n``
        reached the server in this round.
        """
        num_devices = self.fading.shape[1]
        if self.kind == "ideal":
            return np.ones((num_devices, self.num_groups), dtype=bool)
        snr = self.mean_snr * self.fading[round_index]
        if self.scheme == "single_message":
            received = snr >= self.threshold
            return np.repeat(received[:, None], self.num_groups, axis=1)
        lam = self.power_split
        sinr_first = lam * snr / ((1 - lam) * snr + 1.0)
        sinr_second = (1 - lam) * snr
        first = sinr_first >= self.threshold
        second = first & (sinr_second >= self.threshold)
        return np.stack([first, second], axis=1)
