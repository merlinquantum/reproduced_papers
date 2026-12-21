"""Tests of the Phase 4 MerLin photonic block adapter (an adaptation, not the paper's method)."""

from __future__ import annotations

import json
import math

import merlin as ml
import perceval as pcvl
import pytest
import torch
from cayley_unitary_adapters_llm.lib.adapters import (
    AdaptedLinear,
    build_adapted_linear,
    cayley_blocks,
)
from cayley_unitary_adapters_llm.lib.photonic_adapter_merlin import (
    PhotonicBlockDiagonal,
    PhotonicBlockSpec,
    PhotonicEvaluation,
    parse_block_specs,
    set_photonic_evaluation,
)
from common import PROJECT_DIR
from torch import nn

TWO_PHOTON_32 = [
    {"n_photons": 2, "n_modes": 4, "count": 2},  # 2 x 10
    {"n_photons": 2, "n_modes": 3, "count": 2},  # 2 x 6
]


def _transform(groups=TWO_PHOTON_32, dim=32, dtype=torch.float64):
    return PhotonicBlockDiagonal(dim, parse_block_specs(groups), "sign", dtype)


def _perturb(transform, scale=0.3, seed=0):
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for parameter in transform.parameters():
            noise = torch.randn(
                parameter.shape, generator=generator, dtype=torch.float64
            )
            parameter.add_(scale * noise.to(parameter.dtype))


def test_block_dims_are_fock_dimensions_and_must_cover_the_input_exactly():
    assert PhotonicBlockSpec(2, 8, 1).dim == 36
    assert PhotonicBlockSpec(3, 8, 1).dim == 120
    assert PhotonicBlockSpec(2, 7, 1).dim == 28
    with pytest.raises(ValueError, match="cover 32 dims"):
        _transform(dim=33)
    with pytest.raises(ValueError, match="readout 'sign' only"):
        PhotonicBlockDiagonal(
            32, parse_block_specs(TWO_PHOTON_32), "linear", torch.float64
        )
    with pytest.raises(ValueError, match="invalid photonic block group"):
        parse_block_specs([{"n_photons": 2, "n_modes": 1, "count": 1}])


@pytest.mark.parametrize(
    "config_name, n_params",
    [
        ("l1_llama_v7_photonic_n2m8_merlin.json", 113 * 56 + 42),
        ("l1_llama_v7_photonic_n3m8_merlin.json", 34 * 56 + 6 + 12),
    ],
)
def test_llama_configs_cover_v_proj_exactly(config_name, n_params):
    cfg = json.loads((PROJECT_DIR / "configs" / config_name).read_text())
    specs = parse_block_specs(cfg["adapter"]["photonic_blocks"])
    assert sum(spec.dim * spec.count for spec in specs) == 4096
    assert (
        sum(spec.n_modes * (spec.n_modes - 1) * spec.count for spec in specs)
        == n_params
    )
    assert cfg["adapter"]["type"] == "photonic_bdu"
    assert cfg["evaluation"]["emulation_variants"] == []
    assert all(spec.n_photons >= 2 for spec in specs)


def test_identity_initialisation_reproduces_the_input():
    transform = _transform()
    x = torch.randn(5, 7, 32, dtype=torch.float64)
    x[0, 0, :10] = 0.0  # an all-zero block must map to zero
    y = transform(x)
    assert y.shape == x.shape
    assert torch.allclose(y, x, atol=1e-12)


def test_fock_space_is_used_and_the_readout_preserves_block_norms():
    transform = _transform()
    for layer, spec_dim in zip(transform.layers, transform.block_dims, strict=True):
        assert layer.measurement_strategy.computation_space == ml.ComputationSpace.FOCK
        assert layer.output_size == spec_dim
    _perturb(transform)
    x = torch.randn(64, 32, dtype=torch.float64)
    y = transform(x)
    assert not torch.allclose(y, x, atol=1e-3)
    for x_block, y_block in zip(
        torch.split(x, transform.block_dims, -1),
        torch.split(y, transform.block_dims, -1),
        strict=True,
    ):
        assert torch.allclose(x_block.norm(dim=-1), y_block.norm(dim=-1), atol=1e-9)
    assert torch.equal(torch.sign(y), torch.sign(x))


def test_gradients_reach_every_block_and_only_the_adapter():
    base = nn.Linear(32, 5)
    for parameter in base.parameters():
        parameter.requires_grad_(False)
    adapter_cfg = {
        "type": "photonic_bdu",
        "readout": "sign",
        "photonic_blocks": TWO_PHOTON_32,
    }
    wrapped = build_adapted_linear(base, adapter_cfg, torch.float32, 0)
    assert isinstance(wrapped, AdaptedLinear)
    assert isinstance(wrapped.input_transform, PhotonicBlockDiagonal)
    _perturb(wrapped.input_transform, scale=0.2)
    wrapped(torch.randn(16, 32)).pow(2).sum().backward()
    trainable = [p for p in wrapped.parameters() if p.requires_grad]
    assert len(trainable) == len(wrapped.input_transform.layers)
    assert all(
        p.grad is not None and torch.count_nonzero(p.grad) > 0 for p in trainable
    )
    assert base.weight.grad is None


def test_shot_sampling_is_seeded_and_converges_to_the_exact_readout():
    transform = _transform()
    _perturb(transform)
    x = torch.randn(32, 32, dtype=torch.float64)
    exact = transform(x)
    set_photonic_evaluation(
        transform, PhotonicEvaluation(shots=256, phase_imprecision=0.0), 7
    )
    first = transform(x)
    set_photonic_evaluation(
        transform, PhotonicEvaluation(shots=256, phase_imprecision=0.0), 7
    )
    again = transform(x)
    assert torch.equal(first, again)
    assert not torch.allclose(first, exact, atol=1e-6)
    set_photonic_evaluation(
        transform, PhotonicEvaluation(shots=200_000, phase_imprecision=0.0), 0
    )
    many = transform(x)
    assert (many - exact).abs().max() < 0.05 * exact.abs().max()
    set_photonic_evaluation(transform, None, 0)
    assert torch.equal(transform(x), exact)


def test_noisy_twin_uses_the_trained_phases():
    transform = _transform()
    _perturb(transform)
    x = torch.randn(16, 32, dtype=torch.float64)
    exact = transform(x)
    set_photonic_evaluation(
        transform, PhotonicEvaluation(shots=0, phase_imprecision=1e-9), 0
    )
    tiny_noise = transform(x)
    assert torch.allclose(tiny_noise, exact, atol=1e-6)
    set_photonic_evaluation(
        transform, PhotonicEvaluation(shots=0, phase_imprecision=0.2), 0
    )
    noisy = transform(x)
    assert not torch.allclose(noisy, exact, atol=1e-4)
    set_photonic_evaluation(transform, None, 0)


def test_single_photon_ablation_reproduces_the_cayley_adapter_exactly():
    # Hardware-mapping statement for the paper's 2-qubit CUA: one photon in
    # four modes through the interferometer Q gives probabilities |Q x|^2.
    skew = torch.randn(
        1, 6, dtype=torch.float64, generator=torch.Generator().manual_seed(3)
    )
    q = cayley_blocks(skew, 4)[0]
    circuit = pcvl.Circuit(4).add(
        0, pcvl.Unitary(pcvl.Matrix(q.numpy().astype(complex)))
    )
    layer = ml.QuantumLayer(
        circuit=circuit,
        n_photons=1,
        dtype=torch.float64,
        measurement_strategy=ml.MeasurementStrategy.probs(
            computation_space=ml.ComputationSpace.FOCK
        ),
    )
    keys = [tuple(k) for k in layer.output_keys]
    assert keys == [tuple(int(i == k) for i in range(4)) for k in range(4)]
    x = torch.randn(50, 4, dtype=torch.float64)
    amplitudes = (x / x.norm(dim=-1, keepdim=True)).to(torch.complex128)
    probabilities = layer(amplitudes)
    expected = ((x @ q.T) / x.norm(dim=-1, keepdim=True)) ** 2
    assert torch.allclose(probabilities, expected, atol=1e-12)
    photonic = probabilities.sqrt() * torch.sign(x) * x.norm(dim=-1, keepdim=True)
    cayley = (x @ q.T).abs() * torch.sign(x)
    assert torch.allclose(photonic, cayley, atol=1e-10)


def test_identity_phase_is_pi_for_merlin_meshes():
    builder = ml.CircuitBuilder(n_modes=5)
    builder.add_entangling_layer()
    layer = ml.QuantumLayer(
        builder=builder,
        n_photons=2,
        dtype=torch.float64,
        measurement_strategy=ml.MeasurementStrategy.probs(
            computation_space=ml.ComputationSpace.FOCK
        ),
    )
    with torch.no_grad():
        for parameter in layer.parameters():
            parameter.fill_(math.pi)
    basis = torch.eye(layer.output_size, dtype=torch.complex128)
    assert torch.allclose(
        layer(basis), torch.eye(layer.output_size, dtype=torch.float64), atol=1e-12
    )
