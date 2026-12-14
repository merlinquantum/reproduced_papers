"""Data pipeline checks against the paper's split sizes."""

from __future__ import annotations

from copy import deepcopy

import pytest
import torch
from common import REPO_ROOT, load_runtime_ready_config
from lib.data import build_dataloader, build_task, mnist_raw_dir

DATA_ROOT = REPO_ROOT / "data"


def _config(classes):
    cfg = deepcopy(load_runtime_ready_config())
    cfg["dataset"]["classes"] = classes
    # defaults.json caps the splits for a fast default run; these tests need them whole.
    cfg["dataset"]["max_train_samples"] = None
    cfg["dataset"]["max_test_samples"] = None
    cfg["data_root"] = str(DATA_ROOT)
    return cfg


pytestmark = pytest.mark.skipif(
    not (
        mnist_raw_dir({"data_root": str(DATA_ROOT)}) / "train-images-idx3-ubyte.gz"
    ).is_file(),
    reason="MNIST archives not present under data/qfl_natural_gradient (see the README Data section)",
)


@pytest.mark.parametrize(
    "classes, expected",
    [([2, 5], (11379, 1924)), ([1, 3, 7], (19138, 3173))],
)
def test_split_sizes_match_the_paper(classes, expected):
    task = build_task(_config(classes), seed=0)
    assert (task.labels["train"].shape[0], task.labels["test"].shape[0]) == expected
    assert sum(task.description["client_sizes"]) == expected[0]
    assert len(task.client_indices) == 6


def test_batch_shape_and_range():
    loader = build_dataloader(_config([2, 5]), split="train")
    features, labels = next(iter(loader))
    assert features.shape == (256, 8)
    assert labels.shape == (256,)
    assert float(features.min()) >= 0.0 and float(features.max()) <= 1.0


def test_same_seed_gives_same_partition_and_different_seed_differs():
    first = build_task(_config([2, 5]), seed=7)
    again = build_task(_config([2, 5]), seed=7)
    other = build_task(_config([2, 5]), seed=8)
    assert torch.equal(first.client_indices[0], again.client_indices[0])
    assert not torch.equal(first.client_indices[0], other.client_indices[0])
