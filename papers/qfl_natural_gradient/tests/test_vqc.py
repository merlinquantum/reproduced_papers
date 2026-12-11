"""Scientific checks of the statevector simulator and the metric blocks."""

from __future__ import annotations

import math

import pytest
import torch
from lib.vqc import VQCSimulator


def _model(num_qubits=3, num_layers=2, num_classes=2):
    return VQCSimulator(num_qubits, num_layers, num_classes, 3.0, torch.float64)


def _random_inputs(model, seed=0):
    generator = torch.Generator().manual_seed(seed)
    theta = model.initial_parameters("uniform_2pi", 0.1, generator)
    features = torch.rand(1, model.num_qubits, generator=generator, dtype=torch.float64)
    return theta, features


def test_states_are_normalised():
    model = _model(num_qubits=4)
    theta, _ = _random_inputs(model)
    features = torch.rand(5, 4, dtype=torch.float64)
    state, _ = model.run_circuit(theta, features)
    norms = (state.abs() ** 2).sum(dim=1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-12)


def test_encoding_matches_eq1_for_one_qubit():
    model = VQCSimulator(1, 1, 1, 1.0, torch.float64)
    x = torch.tensor([[0.3]], dtype=torch.float64)
    state = model.encode(x)
    expected = torch.tensor([math.cos(math.pi / 2 * 0.3), math.sin(math.pi / 2 * 0.3)])
    assert torch.allclose(state.real[0], expected.to(torch.float64))


def test_cnot_chain_maps_basis_states():
    model = _model(num_qubits=3)
    # |100> -> CNOT(0,1) -> |110> -> CNOT(1,2) -> |111>; state_new = state_old[:, perm]
    permutation = model._cnot_chain
    assert int(permutation[0b111]) == 0b100
    assert int(permutation[0b000]) == 0b000


def test_metric_blocks_equal_exact_fubini_study_blocks():
    """Eqs. 6-10 give the exact Fubini-Study metric inside each rotation family."""
    model = _model(num_qubits=3, num_layers=2)
    theta, features = _random_inputs(model)
    parameters = theta.numel()

    def final_state(flat):
        state, _ = model.run_circuit(flat.reshape(theta.shape), features)
        return torch.cat([state.real[0], state.imag[0]])

    jacobian = torch.autograd.functional.jacobian(final_state, theta.flatten())
    dim = model.dim
    derivative = torch.complex(jacobian[:dim], jacobian[dim:])  # (D, P)
    state = final_state(theta.flatten())
    psi = torch.complex(state[:dim], state[dim:])
    overlap = derivative.conj().T @ psi  # <d_i psi | psi>
    exact = (
        derivative.conj().T @ derivative - overlap[:, None] * overlap.conj()[None, :]
    ).real

    _, recorded = model.run_circuit(theta, features, record_states=True)
    blocks = model.metric_blocks(recorded, metric_scale=0.25)
    width = model.num_qubits
    for layer in range(model.num_layers):
        for family in range(3):
            start = (layer * 3 + family) * width
            exact_block = exact[start : start + width, start : start + width]
            assert torch.allclose(blocks[layer, family], exact_block, atol=1e-10), (
                layer,
                family,
            )
    assert parameters == model.num_parameters


def test_natural_gradient_solves_block_system():
    model = _model(num_qubits=3, num_layers=2)
    theta, features = _random_inputs(model, seed=3)
    _, recorded = model.run_circuit(theta, features, record_states=True)
    blocks = model.metric_blocks(recorded, metric_scale=0.25)
    gradient = torch.randn_like(theta)
    natural = model.natural_gradient(gradient, blocks, damping=1e-3)
    eye = torch.eye(model.num_qubits, dtype=torch.float64)
    reconstructed = ((blocks + 1e-3 * eye) @ natural.unsqueeze(-1)).squeeze(-1)
    assert torch.allclose(reconstructed, gradient, atol=1e-10)


def test_autograd_gradient_matches_finite_differences():
    model = _model(num_qubits=3, num_layers=2)
    theta, features = _random_inputs(model, seed=5)
    labels = torch.tensor([1])

    def loss(values):
        logits, _ = model.forward(values, features)
        return torch.nn.functional.cross_entropy(logits, labels)

    variable = theta.clone().requires_grad_(True)
    (analytic,) = torch.autograd.grad(loss(variable), variable)
    step = 1e-6
    flat = theta.flatten()
    for index in (0, 7, 13):
        plus, minus = flat.clone(), flat.clone()
        plus[index] += step
        minus[index] -= step
        numeric = (
            loss(plus.reshape(theta.shape)) - loss(minus.reshape(theta.shape))
        ) / (2 * step)
        assert float(numeric) == pytest.approx(
            float(analytic.flatten()[index]), abs=1e-7
        )


def test_fast_metric_equals_reference_metric_on_a_batch():
    model = _model(num_qubits=4, num_layers=3)
    generator = torch.Generator().manual_seed(11)
    theta = model.initial_parameters("uniform_2pi", 0.1, generator)
    features = torch.rand(37, 4, generator=generator, dtype=torch.float64)
    _, recorded = model.run_circuit(theta, features, record_states=True)
    fast = model.metric_blocks(recorded, metric_scale=0.25)
    reference = model.metric_blocks_reference(recorded, metric_scale=0.25)
    assert torch.allclose(fast, reference, atol=1e-12)
