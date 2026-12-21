from __future__ import annotations

import copy

import numpy as np
from common import load_runtime_ready_config
from lib.data import build_dataloader, regression_dataset


def _tiny_regression_cfg():
    cfg = copy.deepcopy(load_runtime_ready_config())
    cfg["data"]["regression"].update(
        n_train=5, n_validation=7, n_test=9, shots=200, n_trajectories=2
    )
    return cfg


def test_regression_loader_one_batch_shapes():
    batch = next(iter(build_dataloader(_tiny_regression_cfg(), "train")))
    assert batch[0].shape == (5, 11)
    assert batch[1].shape == (5, 12, 12)
    test_batch = next(iter(build_dataloader(_tiny_regression_cfg(), "test")))
    assert test_batch[0].shape == (9, 11) and test_batch[1].shape == (9, 12, 12)


def test_regression_dataset_is_deterministic_per_seed():
    cfg = _tiny_regression_cfg()
    a, id_a = regression_dataset(cfg, 0)
    b, _ = regression_dataset(cfg, 0)
    c, _ = regression_dataset(cfg, 1)
    assert np.array_equal(a["c_train_mitigated"], b["c_train_mitigated"])
    assert not np.array_equal(a["x_train"], c["x_train"])
    assert np.array_equal(
        a["x_test"], c["x_test"]
    )  # evaluation sets shared across seeds
    assert id_a["name"].startswith("simulated_noise_model")


def test_cache_roundtrip(tmp_path):
    cfg = _tiny_regression_cfg()
    cfg["data_root"] = str(tmp_path)
    cfg["data"]["cache"] = True
    first, _ = regression_dataset(cfg, 0)
    second, identity = regression_dataset(cfg, 0)
    assert "cache" in identity
    assert np.array_equal(first["c_train_raw"], second["c_train_raw"])
