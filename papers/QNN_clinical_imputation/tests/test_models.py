from __future__ import annotations

import math

import pytest
import torch
from common import PROJECT_DIR  # noqa: F401
from lib import models, training


def _qnn_options(shots=None, noise=0.0):
    return {
        "angle_init_scale": math.pi,
        "shots": shots,
        "depolarizing_probability": noise,
    }


def test_parallel_shift_gradient_equals_autograd_for_last_layer():
    torch.manual_seed(0)
    layer = models.ButterflyQNNLayer(8, 3, angle_init_scale=math.pi).double()
    inputs = torch.rand(6, 8, dtype=torch.float64) * 2 - 1
    weights = torch.randn(8, dtype=torch.float64)

    layer.train()
    (layer(inputs) * weights).sum().backward()
    reference = layer.layer_angles[-1].grad.clone()
    layer.zero_grad()

    layer.gradient_method = "parallel_shift_last_layer"
    layer.circuit_evaluations = 0
    (layer(inputs) * weights).sum().backward()
    assert torch.allclose(layer.layer_angles[-1].grad, reference, atol=1e-10)
    assert layer.layer_angles[0].grad is None
    assert layer.circuit_evaluations == 5


def test_identity_coupling_layer_keeps_the_function():
    torch.manual_seed(0)
    layer = models.ButterflyQNNLayer(8, 2, angle_init_scale=math.pi).double()
    inputs = torch.rand(3, 8, dtype=torch.float64)
    before = layer(inputs)
    layer.add_layer(identity=True)
    assert torch.allclose(layer(inputs), before, atol=1e-12)
    assert layer.layer_angles[-1].dtype == torch.float64


@pytest.mark.parametrize(
    ("central", "expected"),
    [("butterfly_qnn", 12), ("givens_butterfly", 12), ("dense", 72), ("none", 0)],
)
def test_central_parameter_counts(central, expected):
    model = models.ImputationRegressor(
        5, 16, 8, central, qnn={**_qnn_options(), "n_active_layers": 3}
    )
    assert model.central_parameter_count() == expected
    assert model(torch.rand(4, 5)).shape == (4,)


def _tensors():
    generator = torch.Generator().manual_seed(0)
    features = torch.randn(96, 5, generator=generator, dtype=torch.float64)
    targets = features[:, 0] - 0.5 * features[:, 1]
    return {
        "train_x": features[:64],
        "train_y": targets[:64],
        "validation_x": features[64:],
        "validation_y": targets[64:],
    }


def test_layerwise_training_trains_only_coupling_layer_and_head_in_stage_two():
    model_cfg = {
        "outer_width": 16,
        "central_width": 8,
        "central": "butterfly_qnn",
        "qnn": _qnn_options(shots=200),
    }
    training_cfg = {
        "strategy": "layerwise",
        "epochs": 3,
        "stage1_epochs": 2,
        "stage2_gradient": "parallel_shift_last_layer",
        "batch_size": 32,
        "learning_rates": [0.01],
        "validation_fraction": 0.2,
    }
    model, report = training.fit_regressor(
        5, model_cfg, training_cfg, _tensors(), seed=1, label="test"
    )
    assert len(model.central.layer_angles) == 3
    assert [p.requires_grad for p in model.central.layer_angles] == [False, False, True]
    assert all(not p.requires_grad for p in model.encoder.parameters())
    assert [record["stage"].split("stage=")[1] for record in report["history"]] == [
        "subcircuits",
        "subcircuits",
        "coupling_layer",
    ]
    # Stage 2: 2 batches x (1 unshifted + 4 shifted circuits) + 1 validation pass.
    assert report["stage2_circuit_evaluations"] == 2 * 5 + 1 + 1
    assert report["central_parameters"] == 12


def test_joint_training_reduces_the_training_error():
    model_cfg = {"outer_width": 16, "central_width": 8, "central": "dense"}
    training_cfg = {
        "strategy": "joint",
        "epochs": 30,
        "batch_size": 32,
        "learning_rates": [0.01, 0.03],
        "validation_fraction": 0.2,
    }
    _, report = training.fit_regressor(
        5, model_cfg, training_cfg, _tensors(), seed=1, label="test"
    )
    history = report["history"]
    assert history[-1]["train_mse"] < 0.5 * history[0]["train_mse"]
    assert set(report["final_validation_mse"]) == {"0.01", "0.03"}
