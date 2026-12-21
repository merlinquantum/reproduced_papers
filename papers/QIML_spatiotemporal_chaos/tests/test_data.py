"""Data-loader checks on the real KS subset (skipped when the file is absent)."""

from __future__ import annotations

import pytest
from common import load_runtime_ready_config
from lib import data as ks_data


def _config_with_data():
    cfg = load_runtime_ready_config()
    try:
        ks_data.resolve_ks_path(cfg)
    except FileNotFoundError:
        pytest.skip("KS data not downloaded (utils/fetch_data.py --only ks)")
    return cfg


def test_split_is_trajectory_disjoint_and_seeded():
    first = ks_data.split_trajectory_indices(300, [0.8, 0.1, 0.1], split_seed=1234)
    again = ks_data.split_trajectory_indices(300, [0.8, 0.1, 0.1], split_seed=1234)
    assert first == again
    assert [len(first[s]) for s in ks_data.SPLIT_NAMES] == [240, 30, 30]
    union = set(first["train"]) | set(first["val"]) | set(first["test"])
    assert len(union) == 300
    assert not set(first["train"]) & set(first["test"])


def test_one_batch_shape_and_pair_alignment():
    cfg = _config_with_data()
    splits = ks_data.load_ks_splits(cfg)
    loader = ks_data.build_dataloader(cfg, "train", splits)
    inputs, targets = next(iter(loader))
    assert inputs.shape == (cfg["dataset"]["batch_size"], 512), inputs.shape
    assert targets.shape == inputs.shape

    # Pair (u_{t-1}, u_t): the first unshuffled validation pair is frames 0 and 1
    # of the first validation trajectory (time t_start-1 and t_start).
    val_inputs, val_targets = next(iter(ks_data.build_dataloader(cfg, "val", splits)))
    trajectory = splits.trajectories["val"][0]
    assert (val_inputs[0].numpy() == trajectory[0]).all()
    assert (val_targets[0].numpy() == trajectory[1]).all()

    expected_train_pairs = len(splits.indices["train"]) * cfg["dataset"]["train_window"]
    assert len(loader.dataset) == expected_train_pairs
