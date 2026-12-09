"""Tests for the Phase 5 classical random-projection control (lib/random_projection.py)."""

from __future__ import annotations

import torch
from lib.random_projection import RandomProjectionReward

N_ATOMS = 5
N_NODES = 9


def _node_batch():
    x = torch.zeros(3, N_NODES, N_ATOMS)
    x[:, 0, 1] = 1.0
    x[:, 1, 2] = 1.0
    return x


def test_output_and_readout_contract():
    """Same contract as the quantum reward modules: (batch, nodes, types) -> (batch, 1)."""
    model = RandomProjectionReward()
    out = model(_node_batch())
    assert out.shape == (3, 1)
    assert torch.isfinite(out).all()
    assert model.linear.in_features == 9
    assert model.linear.out_features == 1


def test_parameter_matching_to_vqc():
    """81 frozen projection weights + 10 trained readout params, matching the VQC."""
    model = RandomProjectionReward()
    assert model.projection.shape == (9, 9)
    assert model.projection.numel() == 81
    assert sum(p.numel() for p in model.parameters()) == 10  # Linear(9,1) only
    assert not model.projection.requires_grad


def test_frozen_projection_receives_no_gradients():
    """Only the Linear(9,1) readout learns, mirroring the released detached-VQC semantics."""
    model = RandomProjectionReward()
    loss = model(_node_batch()).sum()
    loss.backward()
    assert not model.projection.requires_grad
    for name, param in model.named_parameters():
        assert param.grad is not None, f"{name} must receive gradients"
    assert model.linear.weight.grad is not None


def test_bounded_features_match_expval_range():
    """cos() features lie in [-1, 1], like the 9 PauliZ expectation values."""
    model = RandomProjectionReward()
    x = _node_batch()
    feats = torch.flatten(x, start_dim=1)[:, : model.n_features]
    projected = torch.cos(feats @ model.projection.T)
    assert torch.all(projected <= 1.0) and torch.all(projected >= -1.0)


def test_input_truncation_matches_released_code():
    """Only the first 9 flattened node values reach the projection."""
    model = RandomProjectionReward()
    x = _node_batch()
    with torch.no_grad():
        base = model(x)
    altered = x.clone()
    altered[:, 5:, :] = 1.0 - altered[:, 5:, :]
    with torch.no_grad():
        other = model(altered)
    assert torch.allclose(base, other)


def test_construction_is_seed_dependent_and_reproducible():
    """Run seeds must give independent projections (runner seeds torch)."""
    torch.manual_seed(0)
    model_a = RandomProjectionReward()
    torch.manual_seed(1)
    model_b = RandomProjectionReward()
    torch.manual_seed(0)
    model_c = RandomProjectionReward()
    assert not torch.equal(model_a.projection, model_b.projection)
    assert torch.equal(model_a.projection, model_c.projection)
