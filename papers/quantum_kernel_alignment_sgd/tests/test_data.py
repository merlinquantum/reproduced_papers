from __future__ import annotations

import math

import numpy as np
from common import load_project_defaults
from quantum_kernel_alignment_sgd.lib.data import (
    CovariantStream,
    build_dataloader,
    load_splits,
    structure_value,
)


def test_authors_split_sizes_and_one_batch():
    cfg = load_project_defaults()
    splits = load_splits(cfg)
    assert {name: len(split) for name, split in splits.items()} == {
        "train": 25,
        "validation": 149,
        "test": 25,
    }
    features, labels = next(iter(build_dataloader(cfg, "train")))
    assert features.shape == (25, 20)
    assert labels.shape == (25,)
    assert set(labels.tolist()) == {-1, 1}


def test_keeping_first_row_and_full_training_split():
    cfg = load_project_defaults()
    cfg["dataset"].update(drop_first_row=False, train_size=None)
    splits = load_splits(cfg)
    assert len(splits["train"]) == 175
    assert len(splits["validation"]) == 0
    assert len(splits["test"]) == 25
    dropped = load_project_defaults()
    np.testing.assert_array_equal(
        splits["test"].features, load_splits(dropped)["test"].features
    )


def test_structure_value_and_stream():
    stationary = {"initial_structure": math.pi / 2, "period": None}
    assert structure_value(stationary, 7) == math.pi / 2
    drifting = {"initial_structure": 0.0, "period": 1000}
    assert math.isclose(structure_value(drifting, 250), 1.0)
    cfg = load_project_defaults()
    train = load_splits(cfg)["train"]
    stream = CovariantStream(train, drifting, np.random.default_rng(0))
    features, label, structure = stream.draw()
    assert features.shape == (20,)
    assert label in (-1, 1)
    assert math.isclose(structure, math.sin(2 * math.pi / 1000))
