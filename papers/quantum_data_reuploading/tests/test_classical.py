"""Checks of the classical control model and the swap-test comparator."""

from __future__ import annotations

import json

import pytest
import torch
from common import PROJECT_DIR, load_runtime_ready_config  # noqa: F401
from lib.classical import (
    ClassicalMLP,
    gate_model_parameter_count,
    matched_hidden_width,
)
from lib.models import FullReuploadModel, build_model
from lib.quantum import density_from_bloch, density_from_statevectors, purity
from lib.runner import train_and_evaluate
from lib.theory import swap_test_purity
from lib.training import train_classifier


def _bloch_states(count: int, seed: int, radius: float = 1.0) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    vectors = torch.randn(count, 3, generator=generator)
    return density_from_bloch(
        radius * vectors / torch.linalg.norm(vectors, dim=1, keepdim=True)
    )


@pytest.mark.parametrize(
    ("dimension", "layers"),
    [(2, 1), (2, 2), (2, 3), (2, 4), (4, 1), (4, 2), (4, 3), (4, 4)],
)
def test_parameter_count_matches_the_gate_model(dimension, layers):
    gate = FullReuploadModel(dimension, layers, "zero", torch.float32)
    assert gate.parameter_count() == gate_model_parameter_count(dimension, layers)
    classical = ClassicalMLP(dimension, layers, torch.float32)
    assert (
        classical.parameter_count()
        == (classical.feature_count + 2) * classical.hidden_width + 1
    )
    # The closest reachable count is within half a hidden unit's worth of parameters.
    assert (
        abs(classical.parameter_count() - gate.parameter_count())
        <= (classical.feature_count + 2) / 2
    )


def test_matched_hidden_width_picks_the_closest_count_and_the_smaller_on_ties():
    assert matched_hidden_width(3, 36) == 7  # (3 + 2) * 7 + 1 = 36 exactly
    assert matched_hidden_width(3, 38) == 7  # counts 36 and 41: 36 is closer
    assert matched_hidden_width(3, 39) == 8  # counts 36 and 41: 41 is closer
    assert (
        matched_hidden_width(2, 31) == 7
    )  # counts 29 and 33 tie: the smaller width wins


def test_features_are_the_generalized_bloch_vector():
    states = _bloch_states(5, 1)
    model = ClassicalMLP(2, 1, torch.float32)
    features = model.features(states)
    assert features.shape == (5, 3)
    expected = torch.stack(
        [
            2 * states[:, 0, 1].real,
            -2 * states[:, 0, 1].imag,
            (states[:, 0, 0] - states[:, 1, 1]).real,
        ],
        dim=1,
    )
    assert torch.allclose(features, expected, atol=1e-6)


def test_two_qubit_features_have_fifteen_components_and_gradients_flow():
    generator = torch.Generator().manual_seed(2)
    vectors = torch.randn(6, 4, dtype=torch.complex64, generator=generator)
    states = density_from_statevectors(torch.nn.functional.normalize(vectors, dim=1))
    torch.manual_seed(0)
    model = ClassicalMLP(4, 2, torch.float32)
    assert model.features(states).shape == (6, 15)
    output = model(states)
    assert output.shape == (6,)
    output.sum().backward()
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()
    )


def test_non_power_of_two_dimension_is_rejected():
    with pytest.raises(ValueError, match="power of two"):
        ClassicalMLP(3, 1, torch.float32)


def test_same_seed_gives_the_same_parameters():
    states = _bloch_states(4, 3)
    outputs = []
    for _ in range(2):
        torch.manual_seed(5)
        outputs.append(ClassicalMLP(2, 2, torch.float32)(states))
    assert torch.equal(outputs[0], outputs[1])


def test_factory_builds_the_classical_model_from_the_config():
    cfg = load_runtime_ready_config()
    cfg["model"].update({"name": "classical_mlp", "layers": 3})
    model = build_model(cfg, 2, torch.float32)
    assert isinstance(model, ClassicalMLP) and model.target_parameters == 52
    with pytest.raises(ValueError, match="input dimension"):
        build_model(cfg, None, torch.float32)


def test_classical_model_fits_an_easy_rule_quickly():
    """The exact-feature network should solve rule (a) almost perfectly."""
    torch.manual_seed(0)
    states = _bloch_states(600, 4)
    z = (states[:, 0, 0] - states[:, 1, 1]).real
    labels = (z.abs() >= 0.5).float()
    splits = {
        name: (states[a:b], labels[a:b])
        for name, (a, b) in {
            "train": (0, 300),
            "validation": (300, 450),
            "test": (450, 600),
        }.items()
    }
    history = train_classifier(
        ClassicalMLP(2, 2, torch.float32),
        splits,
        {
            "epochs": 400,
            "optimizer": "adam",
            "loss": "mse",
            "lr": 0.01,
            "weight_decay": 0.0,
        },
        0.5,
    )
    assert history["test_accuracy"][-1] > 0.9


def test_swap_test_returns_the_purity_of_single_qubit_states():
    generator = torch.Generator().manual_seed(6)
    directions = torch.nn.functional.normalize(
        torch.randn(200, 3, generator=generator), dim=1
    )
    mixed_and_pure = density_from_bloch(
        directions * torch.rand(200, 1, generator=generator)
    )
    assert torch.allclose(
        swap_test_purity(mixed_and_pure), purity(mixed_and_pure), atol=1e-5
    )


def test_swap_test_gives_one_for_pure_and_one_half_for_maximally_mixed_states():
    pure = _bloch_states(3, 7)
    mixed = density_from_bloch(torch.zeros(1, 3))
    assert torch.allclose(swap_test_purity(pure), torch.ones(3), atol=1e-5)
    assert torch.allclose(swap_test_purity(mixed), torch.tensor([0.5]), atol=1e-5)


def test_tiny_classical_run_writes_artifacts_and_is_not_marked_photonic(tmp_path):
    cfg = load_runtime_ready_config()
    cfg["training"]["epochs"] = 3
    cfg["dataset"].update(
        {"task": "purity", "train_size": 64, "val_size": 32, "test_size": 32}
    )
    cfg["model"].update({"name": "classical_mlp", "layers": 2})
    train_and_evaluate(cfg, tmp_path)
    metrics = json.loads((tmp_path / "metrics.json").read_text())
    assert metrics["model"]["name"] == "classical_mlp"
    assert (
        metrics["model"]["parameter_count"] == 36
    )  # width 7 on 3 features matches L = 2
    assert "photonic" not in metrics
    assert (
        json.loads((tmp_path / "run_status.json").read_text())["status"] == "COMPLETED"
    )
