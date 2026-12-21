"""One-batch dataloader checks (Phase 02 requirement) for both data kinds."""

from __future__ import annotations

from copy import deepcopy

import common  # noqa: F401  (puts the repository root on sys.path)
import pytest
import torch
from adversarial_robustness_guarantees.lib.data import (
    build_dataloader,
    mnist_pca_splits,
)
from common import REPO_ROOT, load_runtime_ready_config, requires_mnist


def _mnist_cfg(n_qubits: int = 6) -> dict:
    cfg = deepcopy(load_runtime_ready_config())
    cfg["n_qubits"] = n_qubits
    cfg["data_root"] = str(REPO_ROOT / "data")
    cfg["data"] = {
        "kind": "mnist_pca",
        "digits": [0, 1],
        "angle_max": 3.141592653589793,
        "feature_scaling": "per_component_minmax",
        "feature_placement": "pc1_on_measured",
        "validation_fraction": 0.1,
        "batch_size": 32,
    }
    return cfg


@requires_mnist
def test_mnist_pca_one_batch():
    loader = build_dataloader(_mnist_cfg(), split="train")
    features, labels = next(iter(loader))
    assert features.shape == (32, 6), features.shape
    assert set(labels.unique().tolist()) <= {-1.0, 1.0}
    assert float(features.min()) >= 0.0 and float(features.max()) <= 3.141592653589793


@requires_mnist
def test_mnist_pca_split_sizes():
    cfg = _mnist_cfg()
    test_loader = build_dataloader(cfg, split="test")
    # Standard MNIST test counts for digits 0 and 1: 980 + 1135.
    assert len(test_loader.dataset) == 2115


@requires_mnist
def test_reversed_placement_puts_pc1_on_the_last_qubit():
    cfg = _mnist_cfg()
    default = mnist_pca_splits(cfg)["test"][0]
    cfg["data"]["feature_placement"] = "reversed"
    reversed_angles = mnist_pca_splits(cfg)["test"][0]
    assert torch.equal(reversed_angles, default.flip(-1))


@requires_mnist
def test_global_minmax_keeps_pca_variance_order():
    cfg = _mnist_cfg()
    cfg["data"]["feature_scaling"] = "global_minmax"
    angles = mnist_pca_splits(cfg)["train"][0]
    spread = angles.std(0)
    # One common scale: angle spread follows the PCA explained variance.
    assert torch.all(spread[:-1] >= spread[1:])
    assert float(angles.min()) >= 0.0 and float(angles.max()) <= 3.141592653589793


@requires_mnist
def test_standardise_centres_each_component():
    cfg = _mnist_cfg()
    cfg["data"]["feature_scaling"] = "standardise"
    angles = mnist_pca_splits(cfg)["train"][0]
    assert torch.allclose(
        angles.mean(0),
        torch.full((6,), 3.141592653589793 / 2, dtype=torch.float64),
        atol=0.1,
    )


@pytest.mark.parametrize("key", ["feature_scaling", "feature_placement"])
def test_unknown_feature_mapping_is_rejected(key):
    cfg = _mnist_cfg()
    cfg["data"][key] = "unknown"
    with pytest.raises(ValueError, match=key):
        mnist_pca_splits(cfg)


def test_haar_product_one_batch():
    cfg = deepcopy(load_runtime_ready_config())
    cfg["n_qubits"] = 5
    cfg["data"] = {
        "kind": "haar_product",
        "train_size": 64,
        "test_size": 16,
        "batch_size": 32,
    }
    states, labels = next(iter(build_dataloader(cfg, split="train")))
    assert states.shape == (32, 5, 2), states.shape
    norms = (states.abs() ** 2).sum(-1)
    assert float((norms - 1).abs().max()) < 1e-12
