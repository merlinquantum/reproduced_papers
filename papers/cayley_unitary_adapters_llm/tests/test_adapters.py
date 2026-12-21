"""Numerical behaviour of the Cayley adapter, baselines and QPU emulation."""

from __future__ import annotations

import pytest
import torch
from cayley_unitary_adapters_llm.lib.adapters import (
    AdaptedLinear,
    CayleyBlockDiagonal,
    FixedBlockDiagonal,
    LowRankUpdate,
    QpuEmulation,
    UnconstrainedBlockDiagonal,
    block_layout,
    build_adapted_linear,
    cayley_blocks,
    emulate_qpu_magnitudes,
    sample_shot_histogram,
)
from torch import nn


def _random_cayley(dim=8, block_size=4, scale=0.7, seed=0):
    torch.manual_seed(seed)
    adapter = CayleyBlockDiagonal(dim, block_size, "sign", torch.float64)
    with torch.no_grad():
        adapter.skew_params.normal_(0, scale)
    return adapter


def test_cayley_blocks_are_orthogonal_and_match_formula():
    adapter = _random_cayley(dim=12, block_size=4)
    blocks = adapter.blocks()
    eye = torch.eye(4, dtype=torch.float64)
    assert torch.allclose(
        blocks @ blocks.transpose(1, 2), eye.expand_as(blocks), atol=1e-12
    )
    # Explicit eq. 1 for the first block.
    params = adapter.skew_params[0]
    rows, cols = torch.triu_indices(4, 4, 1)
    skew = torch.zeros(4, 4, dtype=torch.float64)
    skew[rows, cols] = params
    skew = skew - skew.T
    expected = (eye - skew / 2) @ torch.linalg.inv(eye + skew / 2)
    assert torch.allclose(blocks[0], expected, atol=1e-12)


def test_transpose_is_cayley_of_negated_skew():
    adapter = _random_cayley()
    blocks = adapter.blocks()
    negated = cayley_blocks(-adapter.skew_params, 4)
    assert torch.allclose(blocks.transpose(1, 2), negated, atol=1e-12)


@pytest.mark.parametrize(
    ("dim", "block_size", "expected_params"),
    [(576, 4, 864), (4096, 4, 6144), (1536, 4, 2304)],
)
def test_parameter_counts_match_paper(dim, block_size, expected_params):
    adapter = CayleyBlockDiagonal(dim, block_size, "sign", torch.float32)
    assert adapter.skew_params.numel() == expected_params


def test_block_layout_pads_non_divisible_dims():
    assert block_layout(576, 64) == (64, 9)
    assert block_layout(576, 128) == (128, 5)
    assert block_layout(576, "full") == (576, 1)
    assert block_layout(576, "4") == (4, 144)
    with pytest.raises(ValueError):
        block_layout(576, 1)


def test_identity_init_reproduces_the_frozen_projection_exactly():
    torch.manual_seed(0)
    base = nn.Linear(16, 6, bias=False).to(torch.bfloat16)
    x = torch.randn(3, 5, 16).to(torch.bfloat16)
    for readout in ("sign", "linear", "abs"):
        wrapped = AdaptedLinear(
            base, CayleyBlockDiagonal(16, 4, readout, torch.float32)
        )
        expected = base(x.abs()) if readout == "abs" else base(x)
        assert torch.equal(wrapped(x), expected)


def test_sign_readout_and_linear_readout_definitions():
    adapter = _random_cayley(dim=8)
    x = torch.randn(2, 8, dtype=torch.float64)
    mapped = torch.cat(
        [adapter.blocks()[n] @ x[:, 4 * n : 4 * n + 4].T for n in range(2)]
    ).T
    assert torch.allclose(adapter(x), mapped.abs() * torch.sign(x))
    adapter.readout = "linear"
    assert torch.allclose(adapter(x), mapped)


def test_signed_permutation_control_equals_identity_under_sign_readout():
    x = torch.randn(4, 12, dtype=torch.float64)
    control = FixedBlockDiagonal(12, 4, "sign", "signed_permutation", 3, torch.float64)
    assert torch.allclose(control(x), x)


@pytest.mark.parametrize("kind", ["random_orthogonal", "random_permutation"])
def test_random_orthogonal_controls_are_orthogonal(kind):
    control = FixedBlockDiagonal(16, 4, "sign", kind, 1, torch.float64)
    blocks = control.blocks()
    eye = torch.eye(4, dtype=torch.float64)
    assert torch.allclose(
        blocks @ blocks.transpose(1, 2), eye.expand_as(blocks), atol=1e-12
    )


def test_fixed_controls_have_no_trainable_parameters():
    control = FixedBlockDiagonal(16, 4, "sign", "random_gaussian", 1, torch.float64)
    assert not list(control.parameters())


def test_unconstrained_and_lora_start_at_identity_or_zero():
    torch.manual_seed(0)
    x = torch.randn(3, 8)
    dense = UnconstrainedBlockDiagonal(8, 4, "linear", torch.float32)
    assert torch.allclose(dense(x), x)
    lora = LowRankUpdate(8, 5, 1, torch.float32)
    assert torch.equal(lora(x), torch.zeros(3, 5))
    assert lora.lora_a.numel() + lora.lora_b.numel() == 13


def test_gradients_reach_only_adapter_parameters():
    base = nn.Linear(8, 3)
    for parameter in base.parameters():
        parameter.requires_grad_(False)
    wrapped = build_adapted_linear(
        base,
        {
            "type": "cayley_bdu",
            "block_size": 4,
            "readout": "sign",
            "init_skew_std": 0.0,
            "fixed_seed": 0,
        },
        torch.float32,
        0,
    )
    x = torch.randn(5, 8)
    wrapped(x).pow(2).sum().backward()
    grad = wrapped.input_transform.skew_params.grad
    assert grad is not None and torch.count_nonzero(grad) > 0


def test_disabled_adapters_bypass_the_transform():
    adapter = _random_cayley(dim=8)
    base = nn.Linear(8, 2, dtype=torch.float64)
    wrapped = AdaptedLinear(base, adapter)
    x = torch.randn(3, 8, dtype=torch.float64)
    wrapped.adapters_enabled = False
    assert torch.allclose(wrapped(x), base(x))


def test_emulation_converges_to_exact_magnitudes():
    adapter = _random_cayley(dim=8)
    x = torch.randn(64, 8, dtype=torch.float64)
    exact = torch.cat(
        [(x[:, 4 * n : 4 * n + 4] @ adapter.blocks()[n].T).abs() for n in range(2)],
        dim=1,
    )
    generator = torch.Generator().manual_seed(0)
    estimate = emulate_qpu_magnitudes(
        x, adapter.blocks(), 8, 4, QpuEmulation(shots=200_000), generator
    )
    assert torch.allclose(estimate, exact, atol=0.02 * x.abs().max())


def test_full_depolarisation_gives_uniform_magnitudes():
    adapter = _random_cayley(dim=4)
    x = torch.randn(16, 4, dtype=torch.float64)
    generator = torch.Generator().manual_seed(0)
    estimate = emulate_qpu_magnitudes(
        x,
        adapter.blocks(),
        4,
        4,
        QpuEmulation(shots=400_000, depolarizing_lambda=1.0),
        generator,
    )
    expected = x.norm(dim=1, keepdim=True) / 2.0 * torch.ones_like(x)
    assert torch.allclose(estimate, expected, rtol=0.02)


def test_emulation_handles_zero_slices_and_padding():
    adapter = CayleyBlockDiagonal(6, 4, "sign", torch.float64)
    x = torch.zeros(2, 6, dtype=torch.float64)
    adapter.emulation = QpuEmulation(shots=16)
    assert torch.equal(adapter(x), x)


def test_emulation_rejects_non_power_of_two_blocks():
    adapter = CayleyBlockDiagonal(6, 6, "sign", torch.float64)
    adapter.emulation = QpuEmulation(shots=16)
    with pytest.raises(ValueError):
        adapter(torch.randn(1, 6, dtype=torch.float64))


def test_shot_histogram_matches_multinomial_statistics():
    probabilities = torch.tensor(
        [[0.1, 0.2, 0.3, 0.4], [0.0, 0.0, 1.0, 0.0], [0.25, 0.25, 0.25, 0.25]],
        dtype=torch.float64,
    ).repeat(4000, 1)
    generator = torch.Generator().manual_seed(0)
    counts = sample_shot_histogram(probabilities, 64, generator)
    assert torch.all(counts.sum(dim=1) == 64)
    assert torch.all(counts >= 0)
    rows = counts.reshape(4000, 3, 4)
    expected_mean = 64 * probabilities[:3]
    expected_variance = 64 * probabilities[:3] * (1 - probabilities[:3])
    assert torch.allclose(rows.mean(0), expected_mean, atol=0.15)
    assert torch.allclose(rows.var(0), expected_variance, rtol=0.1, atol=0.05)
    assert torch.equal(rows[:, 1], torch.tensor([0.0, 0.0, 64.0, 0.0]).expand(4000, 4))


def test_random_cayley_init_is_seeded_orthogonal_and_off_identity():
    def build(std: float, seed: int):
        base = nn.Linear(8, 3)
        return build_adapted_linear(
            base,
            {
                "type": "cayley_bdu",
                "block_size": 4,
                "readout": "sign",
                "init_skew_std": std,
                "fixed_seed": seed,
            },
            torch.float32,
            0,
        ).input_transform

    identity = build(0.0, 0)
    assert torch.count_nonzero(identity.skew_params) == 0
    first, again, other = build(0.5, 0), build(0.5, 0), build(0.5, 1)
    assert torch.equal(first.skew_params, again.skew_params)
    assert not torch.equal(first.skew_params, other.skew_params)
    blocks = first.blocks()
    eye = torch.eye(4).expand_as(blocks)
    assert torch.allclose(blocks @ blocks.transpose(-1, -2), eye, atol=1e-5)
    assert (blocks - eye).abs().max() > 0.1
