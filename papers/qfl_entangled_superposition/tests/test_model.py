from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F
from lib.model import SlimmableQNN, evaluate_depths, local_loss


def make_model(architecture="cu", dtype=torch.float64):
    return SlimmableQNN(architecture, 3, 2.0, dtype)


def sample_batch(n=6):
    generator = torch.Generator().manual_seed(0)
    images = torch.rand(n, 4, 4, generator=generator, dtype=torch.float64)
    labels = torch.randint(0, 4, (n,), generator=generator)
    return images, labels


@pytest.mark.parametrize("architecture", ["cu", "rotation_cnot"])
def test_parameter_count_matches_table_one(architecture):
    model = make_model(architecture)
    params = model.initial_parameters(torch.Generator().manual_seed(1))
    assert params.numel() == 36
    assert params.shape == model.parameter_shape


@pytest.mark.parametrize("architecture", ["cu", "rotation_cnot"])
def test_states_stay_normalised(architecture):
    model = make_model(architecture)
    params = model.initial_parameters(torch.Generator().manual_seed(1))
    images, _ = sample_batch()
    for state in model.states_per_depth(params, images):
        norms = (state.abs() ** 2).reshape(state.shape[0], -1).sum(dim=1)
        assert torch.allclose(norms, torch.ones_like(norms))


def test_cu_layers_with_zero_parameters_are_identity():
    model = make_model("cu")
    images, _ = sample_batch()
    zeros = torch.zeros(model.parameter_shape, dtype=torch.float64)
    states = model.states_per_depth(zeros, images)
    from lib.simulator import encode_images

    encoded = encode_images(images, model.complex_dtype)
    for state in states:
        assert torch.allclose(state, encoded)


def test_autograd_matches_finite_differences_for_ipfd_loss():
    model = make_model("cu")
    images, labels = sample_batch()
    params = model.initial_parameters(torch.Generator().manual_seed(2)).requires_grad_(
        True
    )

    def loss_fn(p):
        return local_loss(
            model, p, images, labels, 0.3, "fidelity", teacher_detached=False
        )[0]

    (grad,) = torch.autograd.grad(loss_fn(params), params)
    eps = 1e-6
    for index in [(0, 0, 0), (1, 2, 1), (2, 3, 2)]:
        shifted = params.detach().clone()
        shifted[index] += eps
        plus = loss_fn(shifted)
        shifted[index] -= 2 * eps
        minus = loss_fn(shifted)
        numeric = (plus - minus).item() / (2 * eps)
        assert grad[index].item() == pytest.approx(numeric, abs=1e-6)


def test_full_depth_only_loss_is_cross_entropy_of_last_depth():
    model = make_model("rotation_cnot")
    images, labels = sample_batch()
    params = model.initial_parameters(torch.Generator().manual_seed(3))
    loss, _ = local_loss(
        model, params, images, labels, 0.5, "none", full_depth_only=True
    )
    logits = model.logits_from_states(model.states_per_depth(params, images))[-1]
    assert loss.item() == pytest.approx(F.cross_entropy(logits, labels).item())


def test_fidelity_distance_vanishes_for_identity_layers_and_last_depth_has_none():
    model = make_model("cu")
    images, labels = sample_batch()
    zeros = torch.zeros(model.parameter_shape, dtype=torch.float64)
    _, diagnostics = local_loss(model, zeros, images, labels, 0.01, "fidelity")
    assert diagnostics["distance_depth_1"] == pytest.approx(0.0, abs=1e-12)
    assert "distance_depth_3" in diagnostics and diagnostics["distance_depth_3"] == 0.0


def test_unknown_distillation_and_architecture_rejected():
    model = make_model("cu")
    images, labels = sample_batch()
    params = model.initial_parameters(torch.Generator().manual_seed(4))
    with pytest.raises(ValueError):
        local_loss(model, params, images, labels, 0.5, "bogus")
    with pytest.raises(ValueError):
        SlimmableQNN("nope", 3, 2.0)


def test_evaluate_depths_returns_one_value_per_depth():
    model = make_model("cu")
    images, labels = sample_batch(10)
    params = model.initial_parameters(torch.Generator().manual_seed(5))
    result = evaluate_depths(model, params, images, labels, chunk_size=4)
    for key in ("accuracy", "fidelity_to_full", "entanglement_entropy"):
        assert len(result[key]) == 3
    assert result["fidelity_to_full"][-1] == pytest.approx(1.0)
    assert all(0.0 <= a <= 1.0 for a in result["accuracy"])


def test_lambda_on_selects_which_term_lambda_multiplies():
    model = make_model("cu")
    images, labels = sample_batch()
    params = model.initial_parameters(torch.Generator().manual_seed(6))
    ce_only = local_loss(
        model, params, images, labels, 1.0, "fidelity", lambda_on="cross_entropy"
    )[0]
    label_training = local_loss(
        model, params, images, labels, 0.0, "fidelity", lambda_on="distillation"
    )[0]
    no_distillation = local_loss(model, params, images, labels, 0.5, "none")[0]
    assert ce_only.item() == pytest.approx(label_training.item())
    assert ce_only.item() == pytest.approx(no_distillation.item())
    with pytest.raises(ValueError):
        local_loss(model, params, images, labels, 0.5, "fidelity", lambda_on="bogus")


def test_projector_readout_logits_are_scaled_probabilities():
    model = SlimmableQNN("cu", 3, 5.0, torch.float64, readout="two_qubit_projectors")
    params = model.initial_parameters(torch.Generator().manual_seed(0))
    images = torch.rand(4, 4, 4, dtype=torch.float64)
    logits = model.logits_from_states(model.states_per_depth(params, images))
    for depth_logits in logits:
        assert depth_logits.shape == (4, 4)
        assert torch.allclose(
            depth_logits.sum(dim=1), torch.full((4,), 5.0, dtype=torch.float64)
        )


def test_unknown_readout_and_mapping_raise():
    with pytest.raises(ValueError):
        SlimmableQNN("cu", 3, 2.0, readout="x_parity")
    with pytest.raises(ValueError):
        SlimmableQNN("cu", 3, 2.0, pixel_mapping="diagonal")
