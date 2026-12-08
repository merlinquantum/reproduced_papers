"""Uplink channel of SlimQFL (paper Eqs. 19-21, Algorithm 2 lines 4-11).

Each device n in round t draws a Rayleigh-fading power gain g ~ Exp(1) and gets
the rate R = log2(1 + g / sigma^2) (Eq. 19). With channel knowledge at the
transmitter (opportunistic transmission), a message with code rate u arrives
iff R >= u. SlimQFL sends pole+angle when R >= u_whole and only the pole when
u_pole <= R < u_whole (Eqs. 20-21).

The thresholds are not stated in the paper. We use payload-proportional
thresholds (a fixed time slot: required rate proportional to the payload):
``u_small = small_payload_fraction * u_whole`` with fraction 4/40 = 0.1 (pole vs
whole QSNN), see LOG.md Reproducibility Assessment and proxy decision D2.
"""

from __future__ import annotations

import math

import numpy as np


def noise_power(noise_db: float) -> float:
    """Linear noise power sigma^2 from dB (g has unit mean)."""
    return 10.0 ** (noise_db / 10.0)


def outage_probability(threshold: float, noise_db: float) -> float:
    """Closed form P(R < u) = 1 - exp(-(2^u - 1) sigma^2) for g ~ Exp(1)."""
    return 1.0 - math.exp(-(2.0**threshold - 1.0) * noise_power(noise_db))


class UplinkChannel:
    """Per-round, per-device message reception.

    Parameters
    ----------
    channel_cfg : dict
        ``kind`` ('rayleigh' or 'ideal'), ``noise_power_db``, ``u_whole``,
        ``small_payload_fraction``.
    seed : int
        Run seed; the gains use sub-stream 7919 and are identical for every
        method of a seed (paired comparisons).
    num_devices, num_rounds : int
    """

    def __init__(self, channel_cfg: dict, seed: int, num_devices: int, num_rounds: int):
        self.kind = channel_cfg["kind"]
        if self.kind not in ("rayleigh", "ideal"):
            raise ValueError(f"Unknown channel kind {self.kind!r}")
        self.noise_db = float(channel_cfg["noise_power_db"])
        u_whole = float(channel_cfg["u_whole"])
        self.thresholds = {
            "whole": u_whole,
            "small": float(channel_cfg["small_payload_fraction"]) * u_whole,
        }
        rng = np.random.default_rng([seed, 7919])
        self.gains = rng.exponential(1.0, size=(num_rounds, num_devices))
        self.rates = np.log2(1.0 + self.gains / noise_power(self.noise_db))

    def received(self, round_index: int, message: str) -> np.ndarray:
        """Boolean mask ``(num_devices,)`` of devices whose ``message`` arrives."""
        if self.kind == "ideal":
            return np.ones(self.rates.shape[1], dtype=bool)
        return self.rates[round_index] >= self.thresholds[message]

    def summary(self) -> dict:
        """Thresholds and analytic outage probabilities for the run record."""
        return {
            "kind": self.kind,
            "noise_power_db": self.noise_db,
            "thresholds": self.thresholds,
            "analytic_outage": {
                name: (
                    0.0
                    if self.kind == "ideal"
                    else outage_probability(value, self.noise_db)
                )
                for name, value in self.thresholds.items()
            },
        }
