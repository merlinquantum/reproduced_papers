from __future__ import annotations

import importlib
import json
import math
from copy import deepcopy

import merlin as ml
import pytest
import torch
from common import load_runtime_ready_config, requires_mnist
from lib.model import evaluate_depths, local_loss
from lib.model_merlin import NUM_PHOTONS, PhotonicSlimmableQNN
from lib.runner import build_model
from test_smoke import run_config

FOCK_DIMENSION = math.comb(6 + NUM_PHOTONS - 1, NUM_PHOTONS)  # 56


def photonic(architecture="mzi_mesh", **kwargs):
    return PhotonicSlimmableQNN(architecture, 3, 2.0, torch.float64, **kwargs)


def fidelity(a, b):
    overlap = (a.conj() * b).sum(dim=1)
    return overlap.abs() ** 2


def test_shapes_normalisation_and_fock_space():
    model = photonic()
    assert model.computation_space == ml.ComputationSpace.FOCK
    params = model.initial_parameters(torch.Generator().manual_seed(0))
    assert params.shape == (3, 12)
    images = torch.rand(5, 4, 4, dtype=torch.float64)
    states = model.states_per_depth(params, images)
    assert [s.shape for s in states] == [(5, FOCK_DIMENSION)] * 3
    for state in states:
        norms = (state.abs() ** 2).sum(dim=1)
        assert torch.allclose(norms, torch.ones(5, dtype=torch.float64))
    logits = model.logits_from_states(states)
    assert [lg.shape for lg in logits] == [(5, 4)] * 3
    assert all(torch.all(lg.abs() <= 2.0 + 1e-9) for lg in logits)


def test_zero_phase_mzi_blocks_are_identity_but_fixed_mixing_is_not():
    images = torch.rand(6, 4, 4, dtype=torch.float64)
    zeros = torch.zeros(3, 12, dtype=torch.float64)
    mesh_states = photonic().states_per_depth(zeros, images)
    for state in mesh_states:
        assert torch.allclose(
            fidelity(mesh_states[-1], state), torch.ones(6, dtype=torch.float64)
        )
    mixing_states = photonic("phase_fixed_mixing").states_per_depth(zeros, images)
    assert fidelity(mixing_states[-1], mixing_states[0]).mean() < 0.99


def test_gradient_matches_finite_difference():
    model = photonic(init="normal", init_scale=0.3)
    params = model.initial_parameters(torch.Generator().manual_seed(1))
    images = torch.rand(8, 4, 4, dtype=torch.float64)
    labels = torch.randint(0, 4, (8,))
    # Teacher kept in the graph so autograd and the finite difference measure
    # the same total derivative.
    trainable = params.clone().requires_grad_(True)
    loss, _ = local_loss(
        model, trainable, images, labels, 0.5, "fidelity", teacher_detached=False
    )
    (gradient,) = torch.autograd.grad(loss, trainable)
    assert torch.all(gradient.abs().sum(dim=1) > 0), "every block must get gradient"
    step = 1e-6
    shifted = params.clone()
    shifted[1, 4] += step
    with torch.no_grad():
        loss_shifted, _ = local_loss(
            model, shifted, images, labels, 0.5, "fidelity", teacher_detached=False
        )
    numeric = (loss_shifted - loss.detach()) / step
    assert numeric.item() == pytest.approx(gradient[1, 4].item(), rel=1e-4, abs=1e-8)


def test_initial_parameters_are_seeded():
    model = photonic(init="normal", init_scale=0.1)
    first = model.initial_parameters(torch.Generator().manual_seed(7))
    second = model.initial_parameters(torch.Generator().manual_seed(7))
    assert torch.equal(first, second)
    assert first.std() < 0.3


def test_entropy_is_zero_for_product_state_and_bounded():
    model = photonic()
    keys = model.layers[0].output_keys
    basis = torch.zeros(1, FOCK_DIMENSION, dtype=torch.complex128)
    basis[0, keys.index((1, 0, 1, 0, 1, 0))] = 1.0
    assert model.entanglement_entropy(basis).item() == pytest.approx(0.0, abs=1e-9)
    params = torch.rand(3, 12, dtype=torch.float64) * 2 * math.pi
    states = model.states_per_depth(params, torch.rand(4, 4, 4, dtype=torch.float64))
    entropy = model.entanglement_entropy(states[-1])
    assert torch.all(entropy > 0) and torch.all(entropy <= math.log(20) + 1e-9)


def test_evaluate_depths_with_photonic_model():
    model = photonic(init="normal", init_scale=0.1)
    params = model.initial_parameters(torch.Generator().manual_seed(0))
    result = evaluate_depths(
        model, params, torch.rand(10, 4, 4), torch.randint(0, 4, (10,))
    )
    assert result["fidelity_to_full"][-1] == pytest.approx(1.0)
    assert len(result["entanglement_entropy"]) == 3


def test_build_model_passes_config_without_overrides():
    cfg = load_runtime_ready_config()
    model_cfg = deepcopy(cfg["model"])
    model_cfg.update(
        backend="merlin",
        architecture="phase_fixed_mixing",
        init="normal",
        init_scale=0.2,
        encoding_scale=math.pi / 2,
    )
    model = build_model(model_cfg, torch.float64)
    # The shared runtime drops ``lib*`` from sys.modules on every run, so a
    # tiny run earlier in the session reloads the module: compare against
    # the class build_model actually imported.
    live_class = importlib.import_module("lib.model_merlin").PhotonicSlimmableQNN
    assert isinstance(model, live_class)
    assert (model.architecture, model.init, model.init_scale) == (
        "phase_fixed_mixing",
        "normal",
        0.2,
    )
    assert model.observable_scale == cfg["model"]["observable_scale"]
    assert model.encoding_scale == pytest.approx(math.pi / 2)
    with pytest.raises(ValueError):
        build_model(
            {**cfg["model"], "encoding_scale": math.pi / 2}, torch.float64
        )  # gate model has no encoding_scale option
    model_cfg["readout"] = "two_qubit_projectors"
    with pytest.raises(ValueError):
        build_model(model_cfg, torch.float64)
    with pytest.raises(ValueError):
        build_model({**cfg["model"], "backend": "qutip"}, torch.float64)


def test_unknown_photonic_architecture_raises():
    with pytest.raises(ValueError):
        PhotonicSlimmableQNN("cu", 3, 2.0)


@requires_mnist
def test_merlin_config_tiny_run(tmp_path):
    run_dir = run_config(
        "esqfl_merlin.json",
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
    assert metrics["backend"] == "merlin" and metrics["architecture"] == "mzi_mesh"
    assert len(metrics["final_test"]["accuracy"]) == 3


def test_encoding_scale_changes_the_encoded_state():
    images = torch.rand(3, 4, 4, dtype=torch.float64)
    zeros = torch.zeros(3, 12, dtype=torch.float64)
    full = photonic().states_per_depth(zeros, images)[0]
    half = photonic(encoding_scale=math.pi / 2).states_per_depth(zeros, images)[0]
    same_as_half_image = photonic().states_per_depth(zeros, images / 2)[0]
    assert torch.allclose(half, same_as_half_image)
    assert not torch.allclose(full, half)
