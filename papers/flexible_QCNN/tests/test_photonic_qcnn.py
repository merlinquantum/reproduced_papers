"""Tests for the Phase 4 photonic QCNN adaptation and its sweep plumbing."""

from __future__ import annotations

import math
import os
import sys
from copy import deepcopy
from pathlib import Path

import pytest
import torch
from common import PROJECT_DIR, load_project_defaults
from lib.models import count_parameters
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


def test_pooling_matches_merlin_native_qcnn_pooling():
    """QPooling equals MerLin's native QCNNClassifier pooling for window 2.

    MerLin measures the first mode of each window and reinserts a detected
    photon into the second; QPooling measures the second and keeps the first.
    Mirroring the image inside each window aligns the two conventions. MerLin
    returns pure branch states weighted by their probabilities; their mixture
    must equal QPooling's density matrix.
    """
    from merlin.models import QCNNClassifier

    side, batch = 4, 6
    generator = torch.Generator().manual_seed(0)
    image = torch.randn(batch, side, side, generator=generator, dtype=torch.float64)
    image = image / image.flatten(1).norm(dim=1)[:, None, None]

    amplitudes = image.flatten(1).to(torch.complex128)
    rho = amplitudes[:, :, None] * amplitudes[:, None, :].conj()
    ours = QPooling(side, 2)(rho)

    window_mirror = torch.tensor([mode ^ 1 for mode in range(side)])
    mirrored = image[:, window_mirror][:, :, window_mirror]
    native_model = QCNNClassifier(input_shape=(side, side), num_classes=2).double()
    measurement = native_model.layers.QPool_1(
        native_model.amplitude_encode(mirrored[:, None])
    )

    reduced = side // 2
    native = torch.zeros(batch, reduced**2, reduced**2, dtype=torch.complex128)
    for branch in measurement.branches:
        if not native_model.verify_outcome(list(branch.outcome), branch.probability):
            assert torch.allclose(
                branch.probability, torch.zeros_like(branch.probability)
            )
            continue
        state = branch.amplitudes.clone()
        for index, photons in enumerate(branch.outcome):
            if photons > 0:
                reinsert_mode = measurement.measured_modes[index] - index
                state = native_model.reinsert_photon(state.clone(), reinsert_mode)
        branch_vector = torch.zeros(batch, reduced**2, dtype=torch.complex128)
        for basis_index, fock in enumerate(state.basis.iter_states()):
            x_register, y_register = fock[:reduced], fock[reduced:]
            if sum(x_register) == 1 and sum(y_register) == 1:
                flat = x_register.index(1) * reduced + y_register.index(1)
                branch_vector[:, flat] = state.tensor[:, basis_index]
        norm = branch_vector.abs().pow(2).sum(dim=1, keepdim=True).sqrt()
        branch_vector = branch_vector / norm.clamp_min(1e-30)
        weight = branch.probability.to(torch.float64)[:, None, None]
        native += weight * branch_vector[:, :, None] * branch_vector[:, None, :].conj()

    assert torch.allclose(ours, native, atol=1e-6)


def test_dense_uses_unbunched_space_and_threshold_outcomes():
    dense = QDense(2)
    assert dense._slos.computation_space is ComputationSpace.UNBUNCHED
    keys = dense.output_keys()
    assert len(keys) == dense.output_size == 6
    assert all(sum(key) == 2 and max(key) == 1 for key in keys)


def test_photonic_stride_config_candidates_and_shards_partition_them():
    plan = expand_candidates(_overlay("photonic_stride_accuracy_merlin.json"))
    assert len(plan) == 20
    assert {tuple(c["stride"]) for c in plan} == {(1, 2), (2, 2)}
    ids = [candidate_run_id(c) for c in plan]
    assert len(set(ids)) == len(ids)
    shards = [shard_candidates(plan, f"{i}/3") for i in range(3)]
    assert sorted(candidate_run_id(c) for shard in shards for c in shard) == sorted(ids)
    with pytest.raises(ValueError):
        shard_candidates(plan, "3/3")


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
