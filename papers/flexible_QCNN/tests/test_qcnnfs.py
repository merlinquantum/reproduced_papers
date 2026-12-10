from __future__ import annotations

import math

import torch
from lib.models import ConvPoolNet
from lib.qcnnfs import (
    QCNNFSGeometry,
    conv_features,
    fc_probabilities,
    qae_outcome_distribution,
    qcnnfs_forward,
    window_sums,
)


def _unit_images(count: int, seed: int = 0) -> torch.Tensor:
    images = torch.rand(
        count,
        1,
        4,
        4,
        generator=torch.Generator().manual_seed(seed),
        dtype=torch.float64,
    )
    return images / images.flatten(1).norm(dim=1).view(-1, 1, 1, 1)


def test_conv_features_are_bounded_and_match_unfold():
    images = _unit_images(5)
    kernel = torch.tensor([[0.3, -1.2], [0.7, 0.1]], dtype=torch.float64)
    features = conv_features(images, kernel, stride=1)
    assert features.shape == (5, 3, 3)
    assert features.abs().max() <= 1.0
    patch = images[0, 0, 1:3, 0:2]
    assert math.isclose(
        features[0, 1, 0].item(), (patch * kernel / kernel.norm()).sum().item()
    )


def test_window_sums_are_sums():
    feature_map = torch.arange(9, dtype=torch.float64).view(1, 3, 3)
    sums = window_sums(feature_map, 2, 1)
    assert sums[0, 0, 0].item() == 0 + 1 + 3 + 4


def test_fc_distribution_is_normalised():
    probabilities = fc_probabilities(
        torch.tensor([[0.2, -0.5, 0.9, 0.0]], dtype=torch.float64),
        torch.tensor(
            [[0.1, 0.4, -1.0, 0.3], [1.0, -0.2, 0.5, 0.0]], dtype=torch.float64
        ),
    )
    assert torch.isclose(probabilities.sum(), torch.tensor(1.0, dtype=torch.float64))


def test_qae_distribution_is_exact_for_representable_phase():
    # theta / pi = 1/8 is exactly representable with t = 3: all mass on y = 1 and y = 7.
    amplitude = torch.tensor(math.sin(math.pi / 8) ** 2, dtype=torch.float64)
    distribution = qae_outcome_distribution(amplitude, 3)
    assert torch.isclose(distribution.sum(), torch.tensor(1.0, dtype=torch.float64))
    assert torch.isclose(
        distribution[1] + distribution[7], torch.tensor(1.0, dtype=torch.float64)
    )


def test_exact_qcnnfs_reproduces_the_linear_cpnn_decision():
    torch.manual_seed(0)
    model = ConvPoolNet(4, 2, 1, 2, 1, 2, activation="none", bias=False).double()
    images = _unit_images(64, seed=3)
    geometry = QCNNFSGeometry(4, 2, 1, 2, 1, 2)
    out = qcnnfs_forward(
        images,
        model.conv.weight.detach()[0, 0],
        model.fc.weight.detach(),
        geometry,
        qae_bits=None,
        shots=None,
        generator=torch.Generator().manual_seed(0),
    )
    classical = model(images).argmax(1)
    assert torch.equal(out.predictions, classical)


def test_noisy_qcnnfs_runs_for_every_paper_stride():
    images = _unit_images(16)
    for conv_stride, pool_stride in ((1, 1), (1, 2), (2, 1)):
        geometry = QCNNFSGeometry(4, 2, conv_stride, 2, pool_stride, 2)
        fc_weight = torch.randn(2, geometry.num_fc_inputs, dtype=torch.float64)
        out = qcnnfs_forward(
            images,
            torch.randn(2, 2, dtype=torch.float64),
            fc_weight,
            geometry,
            qae_bits=3,
            shots=10,
            generator=torch.Generator().manual_seed(1),
        )
        assert out.predictions.shape == (16,)
        assert out.pooled_features.abs().max() <= 1.0
