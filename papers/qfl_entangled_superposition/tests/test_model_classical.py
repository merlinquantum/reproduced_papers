from __future__ import annotations

import importlib
import json
import math
from copy import deepcopy

import pytest
import torch
from common import load_runtime_ready_config, requires_mnist
from lib.model import SlimmableQNN, evaluate_depths, local_loss
from lib.model_classical import ClassicalSlimmableNet, bloch_features
from lib.runner import build_model
from lib.simulator import encode_images, z_expectations
from test_smoke import run_config


def classical(**kwargs):
    return ClassicalSlimmableNet("ring_residual", 3, 2.0, torch.float64, **kwargs)


def test_parameter_count_matches_the_quantum_models():
    model = classical()
    gate = SlimmableQNN("cu", 3, 2.0)
    assert model.parameter_shape == gate.parameter_shape == (3, 4, 3)
    assert math.prod(model.parameter_shape) == 36


def test_bloch_features_carry_the_encoded_state():
    images = torch.rand(6, 4, 4, dtype=torch.float64)
    features = bloch_features(images, torch.float64)
    assert features.shape == (6, 4, 3)
    assert torch.allclose(
        features.norm(dim=2), torch.ones(6, 4, dtype=torch.float64), atol=1e-12
    )
    state = encode_images(images, torch.complex128)
    assert torch.allclose(features[:, :, 2], z_expectations(state), atol=1e-12)


def test_zero_weights_are_identity_and_logits_are_bounded():
    images = torch.rand(5, 4, 4, dtype=torch.float64)
    model = classical()
    states = model.states_per_depth(torch.zeros(3, 4, 3, dtype=torch.float64), images)
    features = bloch_features(images, torch.float64)
    assert all(torch.allclose(state, features) for state in states)
    params = model.initial_parameters(torch.Generator().manual_seed(0)) * 30
    logits = model.logits_from_states(model.states_per_depth(params, images))
    assert [lg.shape for lg in logits] == [(5, 4)] * 3
    assert all(torch.all(lg.abs() <= 2.0) for lg in logits)


def test_depths_are_prefixes():
    images = torch.rand(4, 4, 4, dtype=torch.float64)
    params = classical().initial_parameters(torch.Generator().manual_seed(3))
    two_layer = ClassicalSlimmableNet("ring_residual", 2, 2.0, torch.float64)
    full = classical().states_per_depth(params, images)
    prefix = two_layer.states_per_depth(params[:2], images)
    assert torch.allclose(full[0], prefix[0]) and torch.allclose(full[1], prefix[1])


def test_gradient_reaches_every_block_and_matches_finite_difference():
    model = classical()
    params = model.initial_parameters(torch.Generator().manual_seed(1))
    images = torch.rand(8, 4, 4, dtype=torch.float64)
    labels = torch.randint(0, 4, (8,))
    trainable = params.clone().requires_grad_(True)
    loss, _ = local_loss(
        model, trainable, images, labels, 0.5, "kl", teacher_detached=False
    )
    (gradient,) = torch.autograd.grad(loss, trainable)
    assert torch.all(gradient.abs().sum(dim=(1, 2)) > 0)
    step = 1e-6
    shifted = params.clone()
    shifted[1, 2, 0] += step
    with torch.no_grad():
        shifted_loss, _ = local_loss(
            model, shifted, images, labels, 0.5, "kl", teacher_detached=False
        )
    numeric = (shifted_loss - loss.detach()) / step
    assert numeric.item() == pytest.approx(gradient[1, 2, 0].item(), rel=1e-4, abs=1e-8)


def test_seeded_initialisation():
    model = classical()
    first = model.initial_parameters(torch.Generator().manual_seed(7))
    assert torch.equal(
        first, model.initial_parameters(torch.Generator().manual_seed(7))
    )
    assert first.std() < 0.3


def test_fidelity_distillation_is_refused_and_quantum_metrics_are_null():
    model = classical()
    params = model.initial_parameters(torch.Generator().manual_seed(0))
    images, labels = torch.rand(10, 4, 4), torch.randint(0, 4, (10,))
    with pytest.raises(ValueError):
        local_loss(model, params, images, labels, 0.5, "fidelity")
    result = evaluate_depths(model, params, images, labels)
    assert result["fidelity_to_full"] is None
    assert result["entanglement_entropy"] is None
    assert len(result["accuracy"]) == 3
    assert result["kl_to_full"][-1] == pytest.approx(0.0, abs=1e-9)


def test_build_model_passes_config_without_overrides():
    cfg = load_runtime_ready_config()
    model_cfg = deepcopy(cfg["model"])
    model_cfg.update(
        backend="classical", architecture="ring_residual", init="normal", init_scale=0.2
    )
    model = build_model(model_cfg, torch.float64)
    # The shared runtime drops ``lib*`` from sys.modules on every run, so a
    # tiny run earlier in the session reloads the module: compare against
    # the class build_model actually imported.
    live_class = importlib.import_module("lib.model_classical").ClassicalSlimmableNet
    assert isinstance(model, live_class)
    assert (model.init, model.init_scale, model.observable_scale) == (
        "normal",
        0.2,
        cfg["model"]["observable_scale"],
    )
    with pytest.raises(ValueError):
        build_model({**model_cfg, "encoding_scale": math.pi / 2}, torch.float64)
    with pytest.raises(ValueError):
        build_model({**model_cfg, "readout": "two_qubit_projectors"}, torch.float64)
    with pytest.raises(ValueError):
        build_model({**model_cfg, "architecture": "cu"}, torch.float64)


@requires_mnist
def test_classical_config_tiny_run(tmp_path):
    run_dir = run_config(
        "esqfl_classical.json",
        tmp_path,
        "--rounds",
        "1",
        "--local-iterations",
        "1",
        "--num-devices",
        "2",
    )
    status = json.loads((run_dir / "run_status.json").read_text())
    assert status["status"] == "COMPLETED"
    metrics = json.loads((run_dir / "metrics.json").read_text())
    assert metrics["backend"] == "classical"
    assert metrics["architecture"] == "ring_residual"
    assert metrics["final_test"]["fidelity_to_full"] is None
    assert len(metrics["final_test"]["accuracy"]) == 3
