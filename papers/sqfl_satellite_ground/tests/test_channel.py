"""Decoding thresholds, power split and successive decoding of the uplink."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest
from common import PROJECT_DIR
from lib.channel import (
    UplinkChannel,
    choose_power_split,
    decode_probabilities,
    free_space_gain,
    sinr_threshold,
)

CHANNEL = json.loads((PROJECT_DIR / "configs" / "defaults.json").read_text())["channel"]


def test_literal_threshold_uses_stated_constants():
    # u = 8 Mbit/s over W / N = 80 MHz: SINR >= 2^0.1 - 1.
    assert math.isclose(sinr_threshold(CHANNEL, 10), 2**0.1 - 1)
    normalized = {**CHANNEL, "threshold_mode": "normalized", "normalized_rate": 2.0}
    assert math.isclose(sinr_threshold(normalized, 10), 3.0)


def test_free_space_gain_is_tiny_at_600_km():
    # Documents the channel-scale gap: about 1.6e-17 at 20 GHz and 600 km with Gs = Gn = 2.
    assert 1.0e-17 < free_space_gain(CHANNEL) < 2.5e-17


def test_power_split_lies_in_slimfl_range_and_beats_neighbours():
    mean_snr, threshold = 10.0, 3.0
    lam = choose_power_split(CHANNEL, mean_snr, threshold)
    assert 0.5 < lam < 1.0
    failures = lambda x: 2 - sum(decode_probabilities(x, mean_snr, threshold))  # noqa: E731
    assert failures(lam) <= failures(min(lam + 0.05, 0.999)) + 1e-12
    assert failures(lam) <= failures(max(lam - 0.05, 0.501)) + 1e-12


@pytest.mark.parametrize("scheme", ["sc_sd", "single_message"])
def test_decode_rates_match_closed_form(scheme):
    cfg = {
        **CHANNEL,
        "threshold_mode": "normalized",
        "normalized_rate": 2.0,
        "avg_snr_db": 12.0,
    }
    channel = UplinkChannel(cfg, scheme, 2, num_devices=50, rounds=2000, seed=3)
    decoded = np.stack([channel.decoded(r) for r in range(2000)])
    expected_first = channel.summary["expected_decode_probability_message1"]
    expected_all = channel.summary["expected_decode_probability_all_messages"]
    assert abs(decoded[..., 0].mean() - expected_first) < 0.01
    assert abs(decoded[..., 1].mean() - expected_all) < 0.01
    assert not np.any(decoded[..., 1] & ~decoded[..., 0])  # successive decoding


def test_fading_is_paired_across_schemes_and_ideal_decodes_everything():
    first = UplinkChannel(CHANNEL, "sc_sd", 2, 10, 5, seed=7)
    second = UplinkChannel(CHANNEL, "single_message", 2, 10, 5, seed=7)
    assert np.array_equal(first.fading, second.fading)
    ideal = UplinkChannel({**CHANNEL, "kind": "ideal"}, "sc_sd", 2, 10, 5, seed=7)
    assert ideal.decoded(0).all()


def test_sc_sd_requires_two_groups():
    with pytest.raises(ValueError):
        UplinkChannel(CHANNEL, "sc_sd", 1, 10, 5, seed=0)
