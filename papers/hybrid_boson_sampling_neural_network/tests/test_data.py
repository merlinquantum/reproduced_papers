"""Data loaders and reference splits.

Ionosphere is committed under data/hybrid_boson_sampling_neural_network; tests of the
other datasets skip until they are downloaded (README, Data section).
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from lib.data import build_dataloader, make_split, resolve_dataset_root
from sklearn.model_selection import train_test_split

UCI = {"ionosphere": (34, 280, 71, 2), "spambase": (57, 3680, 921, 2)}
DATASET_FILES = {
    "ionosphere": "ionosphere/data.csv",
    "spambase": "spambase/spambase.arff",
    "mnist": "mnist/mnist.npz",
    "fashion_mnist": "fashion_mnist/train-images-idx3-ubyte.gz",
}


def config(name: str) -> dict:
    image = name in ("mnist", "fashion_mnist")
    return {
        "data_root": "../../data",
        "dataset": {
            "name": name,
            "test_portion": 1 / 7 if image else 0.2,
            "seed_base": 135 if image else 110,
            "n_samples": 5000 if image else None,
        },
    }


def require_dataset(name: str) -> None:
    """Skip the test when the dataset has not been downloaded."""
    if not (resolve_dataset_root(config(name)) / DATASET_FILES[name]).is_file():
        pytest.skip(f"{name} not downloaded; see the README Data section")


@pytest.mark.parametrize("name", ["ionosphere", "spambase"])
def test_uci_split_sizes_and_normalisation(name):
    require_dataset(name)
    features, n_train, n_test, n_classes = UCI[name]
    data = make_split(config(name), 0)
    assert data.x_train.shape == (n_train, features)
    assert data.x_test.shape == (n_test, features)
    assert data.n_classes == n_classes
    combined = torch.cat([data.x_train, data.x_test])
    assert combined.min() >= 0.0 and combined.max() <= 1.0
    expected_train, expected_test = train_test_split(
        list(range(n_train + n_test)), test_size=0.2, random_state=110
    )
    assert list(data.train_indices) == expected_train
    assert list(data.test_indices) == expected_test


def test_ionosphere_labels_follow_reference():
    data = make_split(config("ionosphere"), 0)
    assert set(torch.cat([data.y_train, data.y_test]).tolist()) == {-1, 1}
    assert (torch.cat([data.y_train, data.y_test]) == 1).sum() == 225


@pytest.mark.parametrize("name", ["mnist", "fashion_mnist"])
def test_image_split_follows_reference(name):
    require_dataset(name)
    data = make_split(config(name), 2)
    assert data.x_train.shape == (4286, 784)
    assert data.x_test.shape == (714, 784)
    assert data.n_classes == 10
    import numpy as np

    rng = np.random.RandomState(137)
    assert np.array_equal(
        data.train_indices, rng.choice(np.arange(60000), size=4286, replace=False)
    )
    assert np.array_equal(
        data.test_indices, rng.choice(np.arange(10000), size=714, replace=False)
    )
    assert 0.0 <= float(data.x_train.min()) and float(data.x_train.max()) <= 1.0


def test_repetitions_change_the_split():
    first = make_split(config("ionosphere"), 0)
    second = make_split(config("ionosphere"), 1)
    assert list(first.test_indices) != list(second.test_indices)


def test_runtime_data_root_resolves_to_repository_data():
    from lib.data import PAPER_DATA_DIRNAME, resolve_dataset_root

    from runtime_lib.data_paths import resolve_data_root

    project_dir = Path(__file__).resolve().parents[1]
    runtime_root = resolve_data_root("../../data", project_dir)
    # Both sides resolve symlinks (the remote checkout links the paper folder).
    assert runtime_root == (project_dir / "../../data").resolve()
    assert (runtime_root / PAPER_DATA_DIRNAME).is_dir()
    assert (
        resolve_dataset_root({"data_root": "../../data"})
        == runtime_root / PAPER_DATA_DIRNAME
    )


def test_build_dataloader_returns_one_full_batch():
    loader = build_dataloader(config("ionosphere"), split="train")
    batch = next(iter(loader))
    assert batch[0].shape == (280, 34)
    assert batch[1].shape == (280,)
