from __future__ import annotations

import json

import numpy as np
import pytest
import torch
from common import PROJECT_DIR
from multiphoton_qml_scaling.lib import metric_learning as ml
from multiphoton_qml_scaling.lib.data import paper_data_dir, vowel_splits
from multiphoton_qml_scaling.lib.safe_pickle import load_pickled_npy


def test_pair_accuracy_floor_for_identical_embeddings():
    labels = torch.arange(7).repeat_interleave(11)
    embeddings = torch.ones(77, 6, dtype=torch.float64) / np.sqrt(6)
    assert abs(ml.pair_accuracy(embeddings, labels, 0.9) - 385 / 2926) < 1e-12


def test_embeddings_are_unit_norm_and_dimension_is_binomial():
    x = torch.rand(4, 12, dtype=torch.float64)
    for n, dimension in zip(range(1, 6), (6, 15, 20, 15, 6)):
        model = ml.QuantumMetricModel(
            "simulation", tuple([1] * n + [0] * (6 - n)), None, bunching=False
        )
        embeddings = model(x)
        assert embeddings.shape == (4, dimension)
        assert torch.allclose(
            embeddings.norm(dim=1), torch.ones(4, dtype=torch.float64)
        )


def _config() -> dict:
    cfg = json.loads((PROJECT_DIR / "configs" / "defaults.json").read_text())
    cfg["data_root"] = None
    return cfg


def test_initialisation_matches_authors_stored_seed():
    try:
        raw = (
            paper_data_dir(_config()) / "authors_raw_data" / "fig4" / "sim_all_logs.npy"
        )
    except FileNotFoundError:
        pytest.skip("authors' raw data not available")
    if not raw.exists():
        pytest.skip("authors' raw data not available")
    logs = load_pickled_npy(raw)
    splits, _ = vowel_splits(_config())
    test_x, test_y = splits["test"]
    for n, seed in [(1, 0), (3, 7)]:
        torch.manual_seed(seed)
        model = ml.QuantumMetricModel(
            "simulation", tuple([1] * n + [0] * (6 - n)), None, bunching=False
        )
        with torch.no_grad():
            loss = ml.pairwise_loss(model(test_x), test_y, 0.9).item()
        assert abs(loss - np.asarray(logs[f"0.90_photon_{n}"][seed])[0, 1]) < 1e-6
