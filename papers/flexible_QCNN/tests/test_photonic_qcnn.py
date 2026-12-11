"""Tests for the Phase 4 photonic QCNN adaptation and the noise-study plumbing."""

from __future__ import annotations

import math
import os
import sys
from copy import deepcopy
from pathlib import Path

import pytest
import torch
from common import PROJECT_DIR, load_project_defaults
from lib.models import ChannelConvPoolNet, GaussianPixelNoise, count_parameters
from lib.photonic_qcnn import (
    OneHotEncoder,
    PhotonicQCNN,
    QConv2d,
    QDense,
    QPooling,
    photonic_parameter_count,
)
from lib.runner import candidate_run_id, expand_candidates, shard_candidates
from merlin import ComputationSpace

from runtime_lib.config import deep_update, load_config

# The user-supplied photonic QCNN code is kept out of git (LOG.md, Phase 4);
# the equivalence test runs only where it has been extracted.
ZIP_SRC = (
    Path(os.environ.get("DATA_DIR", PROJECT_DIR.parents[1] / "data"))
    / "flexible_QCNN/sources/photonic_qcnn_mnist_challenge/mnist-challenge-main"
)


def _overlay(name: str) -> dict:
    cfg = deepcopy(load_project_defaults())
    return deep_update(cfg, load_config(PROJECT_DIR / "configs" / name))


def _random_images(batch: int, side: int) -> torch.Tensor:
    return torch.rand(batch, 1, side, side, generator=torch.Generator().manual_seed(3))


@pytest.mark.parametrize(
    "side,kernel,stride,pool", [(4, 2, 1, 2), (4, 2, 2, 2), (8, 3, 1, 2), (8, 8, 1, 4)]
)
def test_forward_shapes_probabilities_and_parameter_count(side, kernel, stride, pool):
    torch.manual_seed(0)
    model = PhotonicQCNN(side, kernel, stride, pool, num_classes=2)
    log_probs = model(_random_images(5, side))
    assert log_probs.shape == (5, 2)
    assert torch.allclose(log_probs.exp().sum(1), torch.ones(5), atol=1e-5)
    assert count_parameters(model) == photonic_parameter_count(side, kernel, pool)
    probabilities, acceptance = model.output_probabilities(_random_images(5, side))
    assert probabilities.shape == (5, math.comb(2 * side // pool, 2))
    assert torch.all((acceptance > 0) & (acceptance <= 1 + 1e-5))


def test_gradients_reach_every_phase():
    torch.manual_seed(0)
    model = PhotonicQCNN(4, 2, 1, 2, num_classes=2)
    loss = torch.nn.functional.cross_entropy(
        model(_random_images(8, 4)), torch.tensor([0, 1] * 4)
    )
    loss.backward()
    for name, parameter in model.named_parameters():
        assert parameter.grad is not None and parameter.grad.abs().sum() > 0, name


def test_initialisation_is_seeded():
    torch.manual_seed(7)
    first = [p.detach().clone() for p in PhotonicQCNN(8, 3, 1, 2, 2).parameters()]
    torch.manual_seed(7)
    second = list(PhotonicQCNN(8, 3, 1, 2, 2).parameters())
    assert all(torch.equal(a, b) for a, b in zip(first, second))


def test_conv_is_unitary_and_pooling_preserves_trace():
    torch.manual_seed(0)
    conv = QConv2d(4, 2, 1)
    unitary = conv.unitary()
    assert torch.allclose(
        unitary @ unitary.conj().T, torch.eye(16, dtype=unitary.dtype), atol=1e-5
    )
    rho = conv(OneHotEncoder()(_random_images(3, 4)))
    pooled = QPooling(4, 2)(rho)
    traces = torch.diagonal(pooled, dim1=1, dim2=2).real.sum(1)
    assert pooled.shape == (3, 4, 4)
    assert torch.allclose(traces, torch.ones(3), atol=1e-5)


def test_pooling_moves_a_photon_to_its_window():
    image = torch.zeros(1, 4, 4)
    image[0, 3, 1] = 1.0  # X photon in mode 3 (window 1), Y photon in mode 1 (window 0)
    pooled = QPooling(4, 2)(OneHotEncoder()(image))
    expected = torch.zeros(4, 4, dtype=pooled.dtype)
    expected[1 * 2 + 0, 1 * 2 + 0] = 1.0
    assert torch.allclose(pooled[0], expected)


def test_dense_uses_unbunched_space_and_threshold_outcomes():
    dense = QDense(2)
    assert dense._slos.computation_space is ComputationSpace.UNBUNCHED
    keys = dense.output_keys()
    assert len(keys) == dense.output_size == 6
    assert all(sum(key) == 2 and max(key) == 1 for key in keys)


def test_gaussian_pixel_noise_fresh_and_reproducible():
    images = _random_images(4, 4)
    model = GaussianPixelNoise(torch.nn.Identity(), sigma=0.3, seed=11)
    first, second = model(images), model(images)
    assert not torch.allclose(first, second)
    model.reseed(11)
    assert torch.allclose(model(images), first)
    clean = GaussianPixelNoise(torch.nn.Identity(), sigma=0.0, seed=0)(images)
    assert torch.allclose(clean.flatten(1).norm(dim=1), torch.ones(4))
    assert count_parameters(model) == 0


@pytest.mark.parametrize("kernel,per_channel", [(2, 23), (3, 28)])
def test_classical_cnn_parameter_formula(kernel, per_channel):
    for channels in (1, 4):
        model = ChannelConvPoolNet(8, kernel, channels, 2, "leaky_relu")
        assert count_parameters(model) == per_channel * channels + 2


def test_noise_configs_expand_to_the_planned_grid_and_shards_partition_it():
    merlin_cfg = _overlay("noise_size_scaling_merlin.json")
    classical_cfg = _overlay("noise_size_scaling_classical.json")
    n_cells = len(merlin_cfg["noise"]["sigmas"]) * 2 * 3
    merlin_plan = expand_candidates(merlin_cfg)
    classical_plan = expand_candidates(classical_cfg)
    assert len(merlin_plan) == 10 * n_cells
    assert len(classical_plan) == 13 * n_cells
    for plan in (merlin_plan, classical_plan):
        ids = [candidate_run_id(c) for c in plan]
        assert len(set(ids)) == len(ids)
        shards = [shard_candidates(plan, f"{i}/6") for i in range(6)]
        merged = sorted(candidate_run_id(c) for shard in shards for c in shard)
        assert merged == sorted(ids)
    with pytest.raises(ValueError):
        shard_candidates(merlin_plan, "6/6")


def test_photonic_stride_config_candidates():
    plan = expand_candidates(_overlay("photonic_stride_accuracy_merlin.json"))
    assert len(plan) == 20
    assert {tuple(c["stride"]) for c in plan} == {(1, 2), (2, 2)}


@pytest.mark.skipif(
    not ZIP_SRC.exists(), reason="user-supplied photonic QCNN code not extracted"
)
def test_matches_user_supplied_photonic_qcnn_code(monkeypatch):
    import merlin

    original_converter = merlin.CircuitConverter

    def converter_with_keyword_dtype(circuit, specs, dtype=None, **kwargs):
        # The source passes dtype positionally, which MerLin >= 0.5 reads as
        # memristive metadata.
        return original_converter(circuit, specs, dtype=torch.complex64)

    monkeypatch.setattr(merlin, "CircuitConverter", converter_with_keyword_dtype)
    monkeypatch.syspath_prepend(str(ZIP_SRC))
    for module in [m for m in sys.modules if m == "src" or m.startswith("src.")]:
        monkeypatch.delitem(sys.modules, module)
    import src as source

    torch.manual_seed(1)
    for side, kernel, stride, pool in [
        (4, 2, 1, 2),
        (4, 2, 2, 2),
        (8, 3, 1, 2),
        (8, 4, 2, 4),
    ]:
        reference = torch.nn.Sequential(
            source.OneHotEncoder(),
            source.QConv2d((side, side), kernel, stride),
            source.QPooling((side, side), pool),
            source.QDense((side // pool, side // pool)),
        )
        model = PhotonicQCNN(side, kernel, stride, pool, 2)
        with torch.no_grad():
            model.conv.phi_x.copy_(reference[1].phi_x)
            model.conv.phi_y.copy_(reference[1].phi_y)
            model.dense.phi.copy_(reference[3].phi)
            images = torch.rand(4, side, side)
            rho = reference(images)
            expected = torch.diagonal(rho, dim1=1, dim2=2).real
            expected = expected / expected.sum(1, keepdim=True)
            observed, _ = model.output_probabilities(images)
        assert torch.allclose(observed, expected, atol=1e-6), (
            side,
            kernel,
            stride,
            pool,
        )
