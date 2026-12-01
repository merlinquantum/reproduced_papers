"""Phase 05 fair-comparison controls: tuning split, classical matching, floors."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from common import PROJECT_DIR  # noqa: F401  (sys.path setup)
from multiphoton_qml_scaling.lib.data import AuthorsMinibatches, split_indices
from multiphoton_qml_scaling.lib.metric_learning import (
    build_model,
    count_trainable_parameters,
    train,
)

QUANTUM_PARAMETERS = 68
# (embedding dimension, hidden width) -> trainable parameters, frozen in the
# Phase 5 Comparison Plan (LOG.md): h (13 + d) + d.
CLASSICAL_MATCH = {(6, 3): 63, (15, 2): 71, (20, 1): 53, (20, 2): 86}


def test_validation_split_stays_inside_the_authors_training_set():
    train_index, validation_index = split_indices(
        {"split": "authors_validation", "split_seed": None}
    )
    authors_train, authors_test = split_indices(
        {"split": "authors", "split_seed": None}
    )
    assert train_index.size == 147 and validation_index.size == 35
    assert set(train_index).isdisjoint(validation_index)
    assert set(train_index) | set(validation_index) == set(authors_train)
    assert set(validation_index).isdisjoint(authors_test)
    assert np.bincount(validation_index // 37).tolist() == [5] * 7
    assert validation_index[:5].tolist() == list(range(21, 26))


def test_minibatches_follow_the_per_class_training_count():
    labels = torch.arange(7).repeat_interleave(21)
    features = torch.arange(147, dtype=torch.float64)[:, None]
    torch.manual_seed(0)
    x, y = next(AuthorsMinibatches(features, labels))
    assert x.shape == (35, 1) and torch.bincount(y).tolist() == [5] * 7
    positions = (x[:, 0] - 21 * y).long()
    assert int(positions.max()) < 21


def test_authors_minibatch_stream_is_unchanged():
    labels = torch.arange(7).repeat_interleave(26)
    features = torch.arange(182, dtype=torch.float64)[:, None]
    torch.manual_seed(3)
    x, _ = next(AuthorsMinibatches(features, labels))
    torch.manual_seed(3)
    positions = next(
        iter(torch.utils.data.DataLoader(list(range(26)), batch_size=5, shuffle=True))
    ).tolist()
    expected = [c * 26 + j for c in range(7) for j in positions]
    assert x[:, 0].long().tolist() == expected


@pytest.mark.parametrize(("dimension", "width"), sorted(CLASSICAL_MATCH))
def test_classical_parameter_count_and_embedding(dimension, width):
    model = build_model(
        {"kind": "classical", "embedding_dimension": dimension, "hidden_width": width}
    )
    assert count_trainable_parameters(model) == CLASSICAL_MATCH[(dimension, width)]
    embeddings = model(torch.rand(4, 12, dtype=torch.float64))
    assert embeddings.shape == (4, dimension)
    assert bool((embeddings >= 0).all())
    assert torch.allclose(embeddings.norm(dim=1), torch.ones(4, dtype=torch.float64))
    embeddings.sum().backward()
    assert all(p.grad is not None for p in model.parameters())


def test_parameter_match_within_ten_percent_where_an_integer_width_allows():
    within = {
        key
        for key, count in CLASSICAL_MATCH.items()
        if abs(count - QUANTUM_PARAMETERS) <= 0.1 * QUANTUM_PARAMETERS
    }
    assert within == {(6, 3), (15, 2)}
    # d = 20 brackets 68 with h = 1 and h = 2; no integer width is closer.
    assert CLASSICAL_MATCH[(20, 1)] < QUANTUM_PARAMETERS < CLASSICAL_MATCH[(20, 2)]


def test_classical_initialization_is_seeded():
    config = {"kind": "classical", "embedding_dimension": 15, "hidden_width": 2}
    torch.manual_seed(7)
    first = torch.nn.utils.parameters_to_vector(build_model(config).parameters())
    torch.manual_seed(7)
    second = torch.nn.utils.parameters_to_vector(build_model(config).parameters())
    assert torch.equal(first, second)


def test_frozen_circuit_trains_only_the_input_map():
    model = build_model(
        {
            "kind": "quantum",
            "ansatz": "simulation",
            "input_state": [1, 1, 0, 0, 0, 0],
            "bunching": False,
            "freeze_circuit": True,
        }
    )
    assert count_trainable_parameters(model) == 24


def _splits():
    x = torch.rand(14, 12, dtype=torch.float64)
    y = torch.arange(7).repeat(2)
    return {"train_full": (x, y), "test": (x, y)}


def test_raw_feature_floor_is_evaluation_only():
    model = build_model({"kind": "raw_features"})
    assert count_trainable_parameters(model) == 0
    result = train(model, iter(()), _splits(), {"optimizer": "adam", "epochs": 0}, 0.9)
    assert result["final"]["stop_reason"] == "no_training"
    assert result["history"]["epoch"].tolist() == [0]
    with pytest.raises(ValueError, match="epochs = 0"):
        train(model, iter(()), _splits(), {"optimizer": "adam", "epochs": 5}, 0.9)
