from __future__ import annotations

import numpy as np
import pytest
import torch
from lib import federated
from lib.model import SlimmableQNN, local_loss


def test_learning_rate_schedule():
    assert federated.learning_rate_at_round(0.01, 0.001, 0) == pytest.approx(0.01)
    assert federated.learning_rate_at_round(0.01, 0.001, 100) == pytest.approx(
        0.01 / 1.1
    )


def gradients(k=3):
    return torch.stack([(i + 1) * torch.ones(3, 4, 3) for i in range(k)])


def test_aggregate_updates_each_layer_with_mean_of_its_decoders():
    params = torch.zeros(3, 4, 3)
    new, applied, sizes = federated.aggregate(
        params, gradients(), np.array([3, 2, 1]), 0.1, "all_depths_nonempty"
    )
    assert applied and sizes == [3, 2, 1]
    assert new[0].mean().item() == pytest.approx(-0.1 * 2.0)
    assert new[1].mean().item() == pytest.approx(-0.1 * 1.5)
    assert new[2].mean().item() == pytest.approx(-0.1 * 1.0)


def test_aggregate_rules_differ_when_a_depth_is_empty():
    params = torch.zeros(3, 4, 3)
    decoded = np.array([2, 2, 2])
    skipped, applied, sizes = federated.aggregate(
        params, gradients(), decoded, 0.1, "all_depths_nonempty"
    )
    assert not applied and sizes == [3, 3, 0]
    assert torch.equal(skipped, params)
    partial, applied, _ = federated.aggregate(
        params, gradients(), decoded, 0.1, "per_depth"
    )
    assert applied
    assert partial[0].mean().item() < 0 and partial[2].abs().sum().item() == 0.0


def test_aggregate_rejects_unknown_rule():
    with pytest.raises(ValueError):
        federated.aggregate(
            torch.zeros(3, 4, 3), gradients(), np.array([3, 3, 3]), 0.1, "bogus"
        )


def training_cfg(iterations):
    return {
        "local_iterations": iterations,
        "balance_lambda": 0.01,
        "lambda_on": "distillation",
        "distillation": "fidelity",
        "teacher_detached": True,
        "loss_depths": "all",
    }


def test_local_update_with_one_iteration_returns_single_batch_gradient():
    model = SlimmableQNN("cu", 3, 2.0, torch.float64)
    params = model.initial_parameters(torch.Generator().manual_seed(7))
    data_gen = torch.Generator().manual_seed(8)
    images = torch.rand(40, 4, 4, generator=data_gen, dtype=torch.float64)
    labels = torch.randint(0, 4, (40,), generator=data_gen)
    got, _ = federated.local_update(
        model,
        params,
        images,
        labels,
        training_cfg(1),
        8,
        0.01,
        torch.Generator().manual_seed(9),
    )
    index = torch.randperm(40, generator=torch.Generator().manual_seed(9))[:8]
    p = params.clone().requires_grad_(True)
    loss, _ = local_loss(model, p, images[index], labels[index], 0.01, "fidelity", True)
    (expected,) = torch.autograd.grad(loss, p)
    assert torch.allclose(got, expected)


def test_local_update_accumulates_over_iterations():
    model = SlimmableQNN("cu", 3, 2.0, torch.float64)
    params = model.initial_parameters(torch.Generator().manual_seed(7))
    data_gen = torch.Generator().manual_seed(8)
    images = torch.rand(40, 4, 4, generator=data_gen, dtype=torch.float64)
    labels = torch.randint(0, 4, (40,), generator=data_gen)
    one, _ = federated.local_update(
        model,
        params,
        images,
        labels,
        training_cfg(1),
        8,
        0.01,
        torch.Generator().manual_seed(1),
    )
    three, _ = federated.local_update(
        model,
        params,
        images,
        labels,
        training_cfg(3),
        8,
        0.01,
        torch.Generator().manual_seed(1),
    )
    assert three.shape == params.shape and not torch.allclose(one, three)


def test_resolve_power_fractions():
    assert federated.resolve_power_fractions({"scheme": "single_message"}, 3) is None
    cfg = {
        "scheme": "superposition_coding",
        "power_allocation": [0.9, 0.1],
        "channel": {},
    }
    with pytest.raises(ValueError):
        federated.resolve_power_fractions(cfg, 3)
    cfg["power_allocation"] = [0.9, 0.09, 0.01]
    assert federated.resolve_power_fractions(cfg, 3).tolist() == [0.9, 0.09, 0.01]


def test_resolve_device_accepts_cpu_and_rejects_mps():
    assert federated.resolve_device("cpu").type == "cpu"
    with pytest.raises(ValueError):
        federated.resolve_device("mps")
