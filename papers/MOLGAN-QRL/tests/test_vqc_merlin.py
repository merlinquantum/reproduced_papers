"""Tests for the Phase 4 MerLin photonic reward module (lib/vqc_merlin.py)."""

from __future__ import annotations

import pytest
import torch
from lib.vqc_merlin import MerLinRewardModel

N_ATOMS = 5
N_NODES = 9


@pytest.fixture
def node_batch():
    # One-hot node matrices as the runner feeds them: (batch, nodes, atom types).
    x = torch.zeros(3, N_NODES, N_ATOMS)
    x[:, 0, 1] = 1.0
    x[:, 1, 2] = 1.0
    return x


def test_output_and_readout_contract(node_batch):
    """Same contract as the native HybridModel: (batch, nodes, types) -> (batch, 1)."""
    model = MerLinRewardModel(trainable=False)
    out = model(node_batch)
    assert out.shape == (3, 1)
    assert torch.isfinite(out).all()
    assert model.linear.in_features == 9
    assert model.linear.out_features == 1


def test_measurement_yields_one_output_per_mode():
    """mode_expectations must produce 9 outputs, the analogue of the 9 PauliZ expvals."""
    model = MerLinRewardModel(trainable=False)
    assert model.quantum_layer.output_size == 9


def test_frozen_photonic_params_receive_no_gradients(node_batch):
    """Released semantics: frozen photonic circuit; only Linear(9,1) learns."""
    model = MerLinRewardModel(trainable=False)
    loss = model(node_batch).sum()
    loss.backward()
    for name, param in model.named_parameters():
        if name.startswith("quantum_layer"):
            assert not param.requires_grad, f"{name} must be frozen"
            assert param.grad is None, f"{name} must receive no gradient"
        else:
            assert param.grad is not None, f"Readout {name} must receive gradients"


def test_trainable_mesh_receives_gradients(node_batch):
    """Trained semantics: gradients reach the photonic MZI mesh parameters."""
    model = MerLinRewardModel(trainable=True)
    loss = model(node_batch).sum()
    loss.backward()
    photonic = [p for n, p in model.named_parameters() if n.startswith("quantum_layer")]
    assert photonic, "photonic parameters must be registered in the module"
    assert all(p.grad is not None for p in photonic)
    assert any(torch.any(p.grad != 0) for p in photonic)
    assert model.linear.weight.grad is not None


def test_input_truncation_matches_released_code(node_batch):
    """Only the first 9 flattened node values reach the circuit, as in the released code."""
    model = MerLinRewardModel(trainable=False)
    with torch.no_grad():
        base = model(node_batch)
    altered = node_batch.clone()
    altered[:, 5:, :] = 1.0 - altered[:, 5:, :]  # untouched by the first 9 values
    with torch.no_grad():
        other = model(altered)
    assert torch.allclose(base, other)


def test_construction_is_seed_dependent_and_reproducible():
    """Experiment seeds must give independent photonic circuits (runner seeds torch)."""
    torch.manual_seed(0)
    params_a = [
        p.detach().clone() for p in MerLinRewardModel(trainable=True).parameters()
    ]
    torch.manual_seed(1)
    params_b = [
        p.detach().clone() for p in MerLinRewardModel(trainable=True).parameters()
    ]
    torch.manual_seed(0)
    params_c = [
        p.detach().clone() for p in MerLinRewardModel(trainable=True).parameters()
    ]
    assert any(not torch.equal(a, b) for a, b in zip(params_a, params_b))
    assert all(torch.equal(a, c) for a, c in zip(params_a, params_c))


def test_photonic_assumptions_reach_the_circuit():
    """Hardware-aware fields: 4 photons, deterministic 9-mode input state, UNBUNCHED."""
    model = MerLinRewardModel(trainable=False)
    assert model.n_photons == 4
    assert len(model.input_state) == 9
    assert sum(model.input_state) == 4
    assert model.encoding_scale == 1.0


def test_at_least_two_photons_required():
    """Single-photon configurations are smoke-test-only and must be rejected here."""
    with pytest.raises(ValueError):
        MerLinRewardModel(trainable=False, n_photons=1)
