"""Parameter counts, device-batch independence and channel statistics."""

from __future__ import annotations

import math

import common  # noqa: F401
import numpy as np
import torch
from lib.channel import UplinkChannel, outage_probability
from lib.models import build_model, group_sizes

MODEL_CFG = {
    "kind": "qsnn",
    "num_qubits": 4,
    "num_layers": 3,
    "observable_scale_w": 1.6,
    "encoder_layout": "row",
    "pole_init": 0.0,
    "hidden": 3,
}


def test_parameter_counts_match_table2_and_plan():
    qsnn = build_model(MODEL_CFG, 16, 4, torch.float32)
    assert group_sizes(qsnn) == {"pole": 4, "angle": 36}
    mlp = build_model({**MODEL_CFG, "kind": "mlp"}, 16, 4, torch.float32)
    assert group_sizes(mlp) == {"head": 16, "body": 51}
    logistic = build_model({**MODEL_CFG, "kind": "logistic"}, 16, 4, torch.float32)
    assert group_sizes(logistic) == {"head": 68}


def test_devices_do_not_interact():
    for kind in ("qsnn", "mlp", "logistic"):
        model = build_model({**MODEL_CFG, "kind": kind}, 16, 4, torch.float64)
        generator = torch.Generator().manual_seed(1)
        params = {
            name: torch.stack(
                [model.init_parameters(generator, MODEL_CFG)[name] for _ in range(2)]
            ).double()
            for name in model.group_names
        }
        features = torch.rand(2, 5, 16, dtype=torch.float64)
        both = model.logits(params, features)
        alone = model.logits(
            {name: value[:1] for name, value in params.items()}, features[:1]
        )
        assert torch.allclose(both[:1], alone)


def test_outage_matches_monte_carlo_and_thresholds():
    cfg = {
        "kind": "rayleigh",
        "noise_power_db": -20.0,
        "u_whole": 8.0,
        "small_payload_fraction": 0.1,
    }
    channel = UplinkChannel(cfg, seed=0, num_devices=50, num_rounds=2000)
    assert math.isclose(channel.thresholds["small"], 0.8)
    whole = np.mean([channel.received(t, "whole").mean() for t in range(2000)])
    small = np.mean([channel.received(t, "small").mean() for t in range(2000)])
    assert abs((1 - whole) - outage_probability(8.0, -20.0)) < 0.01
    assert abs((1 - small) - outage_probability(0.8, -20.0)) < 0.005
    assert abs(outage_probability(8.0, -40.0) - 0.0252) < 1e-3
    assert abs(outage_probability(8.0, -30.0) - 0.2251) < 1e-3


def test_fading_is_paired_across_methods_and_ideal_receives_all():
    cfg = {
        "kind": "rayleigh",
        "noise_power_db": -30.0,
        "u_whole": 8.0,
        "small_payload_fraction": 0.1,
    }
    first = UplinkChannel(cfg, 4, 10, 20)
    second = UplinkChannel(cfg, 4, 10, 20)
    assert np.array_equal(first.gains, second.gains)
    ideal = UplinkChannel({**cfg, "kind": "ideal"}, 4, 10, 20)
    assert ideal.received(3, "whole").all()


def test_feature_scaling_maps_pixels_to_standardised_angles():
    import numpy as np
    import pytest
    from lib.data import MNIST_MEAN, MNIST_STD, scale_features

    pixels = np.array([[0.0, MNIST_MEAN, 1.0]])
    unit = scale_features(pixels, {"name": "mini_mnist", "feature_scaling": "unit"})
    assert np.array_equal(unit, pixels)
    standard = scale_features(
        pixels, {"name": "mini_mnist", "feature_scaling": "mnist_standardise"}
    )
    # The encoder rotates by pi * feature, so pi * standard is the standardised pixel.
    np.testing.assert_allclose(
        np.pi * standard, [[-MNIST_MEAN / MNIST_STD, 0.0, (1 - MNIST_MEAN) / MNIST_STD]]
    )
    with pytest.raises(ValueError):
        scale_features(
            pixels, {"name": "medical_mnist", "feature_scaling": "mnist_standardise"}
        )
    with pytest.raises(ValueError):
        scale_features(pixels, {"name": "mini_mnist", "feature_scaling": "other"})
