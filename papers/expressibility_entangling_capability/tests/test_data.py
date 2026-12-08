"""One-batch check of the sampled-parameter loader."""

from __future__ import annotations

import pytest
import torch
from common import load_runtime_ready_config
from lib.data import build_dataloader, grid_specs


def test_first_batch_has_expected_structure():
    cfg = load_runtime_ready_config()
    batch = next(iter(build_dataloader(cfg, split="samples")))
    n_pairs = cfg["descriptors"]["n_sample_pairs"][0]
    # Circuit 1 at n = 4, L = 1 has 2 n L = 8 parameters.
    assert batch.spec.circuit_id == "1"
    assert batch.parameters.shape == (2 * n_pairs, 8)
    assert batch.parameters.dtype == torch.float64
    low, high = cfg["descriptors"]["parameter_range"]
    assert batch.parameters.min() >= low
    assert batch.parameters.max() < high


def test_sampling_is_independent_of_grid_order():
    cfg = load_runtime_ready_config()
    full = {b.spec: b.parameters for b in build_dataloader(cfg, split="samples")}
    cfg["circuits"]["ids"] = ["6"]
    subset = next(iter(build_dataloader(cfg, split="samples")))
    assert torch.equal(full[subset.spec], subset.parameters)


def test_haar_sampler_ignores_layers():
    cfg = load_runtime_ready_config()
    cfg["circuits"].update(ids=["haar"], layers=[1, 2, 3])
    specs = grid_specs(cfg)
    assert len(specs) == 1 and specs[0].layers is None
    batch = next(iter(build_dataloader(cfg, split="samples")))
    assert batch.states.shape == (2 * cfg["descriptors"]["n_sample_pairs"][0], 16)


def test_unknown_split_and_missing_key_fail():
    cfg = load_runtime_ready_config()
    with pytest.raises(ValueError, match="Only split"):
        next(iter(build_dataloader(cfg, split="train")))
    del cfg["descriptors"]["seeds"]
    with pytest.raises(KeyError, match="descriptors.seeds"):
        grid_specs(cfg)
