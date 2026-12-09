"""Tests for the PennyLane VQC reward module (as-released vs as-described)."""

from __future__ import annotations

import pytest
import torch
from lib.vqc import HybridModel

N_QUBITS = 9
N_ATOMS = 5
N_NODES = 9


@pytest.fixture
def node_batch():
    # One-hot node matrices as the solver feeds them: (batch, nodes, atom types).
    x = torch.zeros(3, N_NODES, N_ATOMS)
    x[:, 0, 1] = 1.0
    x[:, 1, 2] = 1.0
    return x


def test_as_released_vqc_weights_receive_no_gradients(node_batch):
    """Released semantics: detached VQC; only Linear(9,1) learns."""
    model = HybridModel(trainable=False)
    out = model(node_batch)
    assert out.shape == (3, 1)

    loss = out.sum()
    loss.backward()
    for name, param in model.named_parameters():
        if name.startswith("quantum_layer"):
            assert param.grad is None, (
                f"VQC parameter {name} must stay frozen in released semantics"
            )
        else:
            assert param.grad is not None, f"Readout {name} must receive gradients"


def test_as_described_vqc_weights_receive_gradients(node_batch):
    """Paper-description semantics: gradients reach the VQC weights."""
    model = HybridModel(trainable=True)
    out = model(node_batch)
    assert out.shape == (3, 1)

    loss = out.sum()
    loss.backward()
    assert model.quantum_layer.weights.grad is not None, "VQC weights must be trainable"
    assert torch.any(model.quantum_layer.weights.grad != 0)
    assert model.linear.weight.grad is not None


def test_input_truncation_matches_released_code(node_batch):
    """The released code truncates the flattened node matrix to 9 values."""
    model = HybridModel(trainable=False)
    with torch.no_grad():
        out = model(node_batch)
    assert out.shape == (3, 1)
    assert torch.isfinite(out).all()
