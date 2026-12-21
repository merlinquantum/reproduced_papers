from __future__ import annotations

import copy

import pytest
import torch
from common import load_runtime_ready_config
from lib.data import build_dataloader, load_split


@pytest.fixture(scope="module")
def cfg():
    config = load_runtime_ready_config()
    config["dataset"]["classes"] = [6, 9]
    return config


def test_train_batch_shape_and_normalisation(cfg):
    images, targets = next(iter(build_dataloader(cfg, "train")))
    assert images.shape == (cfg["training"]["batch_size"], 1, 4, 4)
    norms = images.flatten(1).norm(dim=1)
    assert torch.allclose(norms, torch.ones_like(norms))
    assert set(targets.tolist()) <= {0, 1}


def test_test_subset_is_seeded(cfg):
    first, _ = load_split(cfg, "test_subset", 0)
    again, _ = load_split(cfg, "test_subset", 0)
    other, _ = load_split(cfg, "test_subset", 1)
    assert first.shape[0] == 128
    assert torch.equal(first, again)
    assert not torch.equal(first, other)


def test_point_sampled_bilinear_requires_explicit_drop(cfg):
    plain = copy.deepcopy(cfg)
    plain["dataset"]["antialias"] = False
    with pytest.raises(ValueError, match="all zero"):
        load_split(plain, "test", 0)
    plain["dataset"]["drop_zero_images"] = True
    images, _ = load_split(plain, "test", 0)
    assert images.shape[0] < load_split(cfg, "test", 0)[0].shape[0]
