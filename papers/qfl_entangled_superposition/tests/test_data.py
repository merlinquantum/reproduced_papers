from __future__ import annotations

import numpy as np
import pytest
from common import load_runtime_ready_config, requires_mnist
from lib import data


def test_block_average_downsampling():
    images = np.zeros((1, 28, 28))
    images[0, :7, :7] = 1.0
    out = data.downsample_area(images, 4)
    assert out.shape == (1, 4, 4)
    assert out[0, 0, 0] == 1.0 and out.sum() == 1.0
    assert data.downsample_area(np.ones((2, 28, 28)), 4).min() == 1.0
    with pytest.raises(ValueError):
        data.downsample_area(np.ones((1, 28, 28)), 5)


def test_dirichlet_partition_is_disjoint_with_fixed_size_and_alpha_controls_skew():
    labels = np.random.default_rng(0).integers(0, 4, size=20_000)

    def skew(alpha):
        parts = data.dirichlet_device_partition(
            labels, 10, 128, alpha, 4, np.random.default_rng(1)
        )
        flat = np.concatenate(parts)
        assert len(flat) == len(set(flat.tolist())) == 1280
        assert all(len(p) == 128 for p in parts)
        return np.mean([np.bincount(labels[p], minlength=4).max() / 128 for p in parts])

    assert skew(0.1) > skew(10.0) + 0.2


@requires_mnist
def test_dataloader_batch_shape_on_real_mnist():
    cfg = load_runtime_ready_config()
    train = data.build_dataloader(cfg, "train")
    images, labels = next(iter(train))
    assert images.shape == (32, 4, 4), images.shape
    assert 0.0 <= images.min() and images.max() <= 1.0
    assert set(labels.tolist()) <= {0, 1, 2, 3}
    assert len(train.dataset) == 10 * 128
    assert len(data.build_dataloader(cfg, "validation").dataset) == 1000
    assert len(data.build_dataloader(cfg, "test").dataset) == 4157
    with pytest.raises(ValueError):
        data.build_dataloader(cfg, "other")
