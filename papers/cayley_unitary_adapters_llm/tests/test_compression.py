"""Truncated-SVD substitute backbone (S0)."""

from __future__ import annotations

import pytest
import torch
from cayley_unitary_adapters_llm.lib.compression import (
    LowRankLinear,
    compress_projections_svd,
    load_compressed,
    save_compressed,
    uniform_fraction_ranks,
    uniform_rank_fraction_ranks,
)
from common import tiny_llama


def test_uniform_fraction_ranks_hit_the_budget():
    shapes = {"a": (576, 576), "b": (1536, 576), "c": (576, 1536)}
    target = 1_000_000
    ranks, fraction = uniform_fraction_ranks(shapes, target)
    used = sum(ranks[n] * (o + i) for n, (o, i) in shapes.items())
    assert used <= target
    assert used > 0.97 * target
    assert 0 < fraction < 1


def test_compression_meets_target_and_roundtrips(tmp_path):
    model = tiny_llama(vocab_size=128, hidden=64, layers=2)
    total = sum(p.numel() for p in model.parameters())
    target = int(total * 0.8)
    record = compress_projections_svd(
        model, "uniform_fraction", target_total_params=target
    )
    assert record["n_projections"] == 14
    assert record["total_params_after"] <= target
    assert record["total_params_after"] > target - 0.03 * total
    assert all(
        isinstance(m, LowRankLinear)
        for n, m in model.named_modules()
        if n.endswith("q_proj")
    )

    input_ids = torch.randint(0, 128, (2, 7))
    with torch.no_grad():
        compressed_logits = model(input_ids=input_ids).logits
    save_compressed(model, record, tmp_path)

    fresh = tiny_llama(vocab_size=128, hidden=64, layers=2)
    loaded_record = load_compressed(fresh, tmp_path)
    assert loaded_record["ranks"] == record["ranks"]
    with torch.no_grad():
        assert torch.allclose(
            fresh(input_ids=input_ids).logits, compressed_logits, atol=1e-6
        )


def test_each_projection_becomes_its_best_rank_r_approximation():
    model = tiny_llama(vocab_size=128, hidden=32, layers=1)
    originals = {
        name: module.weight.detach().clone()
        for name, module in model.named_modules()
        if name.endswith(("q_proj", "down_proj"))
    }
    total = sum(p.numel() for p in model.parameters())
    record = compress_projections_svd(
        model, "uniform_fraction", target_total_params=int(total * 0.9)
    )
    for name, weight in originals.items():
        module = model.get_submodule(name)
        rank = record["ranks"][name]
        u, s, vh = torch.linalg.svd(weight, full_matrices=False)
        best = u[:, :rank] @ torch.diag(s[:rank]) @ vh[:rank]
        reconstructed = module.second.weight @ module.first.weight
        assert torch.allclose(reconstructed, best, atol=1e-5)


def test_unknown_rank_allocation_fails_clearly():
    with pytest.raises(ValueError):
        compress_projections_svd(
            tiny_llama(vocab_size=64, hidden=32, layers=1),
            "energy",
            target_total_params=10_000,
        )


def test_rank_fraction_keeps_a_share_of_each_full_rank():
    ranks = uniform_rank_fraction_ranks({"a": (1536, 576), "b": (192, 576)}, 0.5)
    assert ranks == {"a": 288, "b": 96}
    with pytest.raises(ValueError):
        uniform_rank_fraction_ranks({"a": (4, 4)}, 0.0)


def test_rank_fraction_compression_roundtrips_and_is_exact_at_full_rank(tmp_path):
    model = tiny_llama(vocab_size=128, hidden=32, layers=1)
    input_ids = torch.randint(0, 128, (2, 5))
    with torch.no_grad():
        dense_logits = model(input_ids=input_ids).logits
    record = compress_projections_svd(model, "uniform_rank_fraction", rank_fraction=1.0)
    assert record["rank_fraction"] == 1.0 and record["target_total_params"] is None
    with torch.no_grad():
        assert torch.allclose(
            model(input_ids=input_ids).logits, dense_logits, atol=1e-4
        )
    save_compressed(model, record, tmp_path)
    fresh = tiny_llama(vocab_size=128, hidden=32, layers=1)
    assert load_compressed(fresh, tmp_path)["ranks"] == record["ranks"]


def test_allocation_settings_must_match_the_allocation():
    model = tiny_llama(vocab_size=64, hidden=32, layers=1)
    with pytest.raises(ValueError):
        compress_projections_svd(model, "uniform_rank_fraction", target_total_params=1)
    with pytest.raises(ValueError):
        compress_projections_svd(model, "uniform_fraction", rank_fraction=0.5)
