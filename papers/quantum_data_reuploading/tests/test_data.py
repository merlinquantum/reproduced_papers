"""Checks of the synthetic state generators and the dataloader."""

from __future__ import annotations

import pytest
import torch
from common import load_runtime_ready_config
from lib.data import (
    CLASSIFICATION_TASKS,
    PURITY_THRESHOLD,
    build_dataloader,
    generate_split,
    polynomial_target_values,
    renyi2_entropy_bits,
)
from lib.quantum import bloch_vector, purity, reduced_state_first_qubit


def _config(task: str, **dataset_overrides) -> dict:
    cfg = load_runtime_ready_config()
    cfg["dataset"].update({"task": task, "entropy_threshold": 0.3, **dataset_overrides})
    return cfg


def _input_dimension(task: str) -> int:
    return 4 if task == "entanglement_entropy" else 2


@pytest.mark.parametrize("task", CLASSIFICATION_TASKS)
def test_one_batch_has_expected_shape_and_dtype(task):
    cfg = _config(task)
    loader = build_dataloader(cfg, split="train")
    inputs, labels = next(iter(loader))
    dimension = _input_dimension(task)
    assert inputs.shape == (1000, dimension, dimension), inputs.shape
    assert inputs.dtype == torch.complex64
    assert labels.shape == (1000,)
    assert labels.dtype == torch.float32
    assert set(labels.unique().tolist()) <= {0.0, 1.0}
    assert len(loader) == 1


@pytest.mark.parametrize("task", CLASSIFICATION_TASKS)
def test_inputs_are_valid_density_matrices(task):
    states = generate_split(_config(task), "train").inputs
    assert torch.allclose(states, states.conj().transpose(1, 2), atol=1e-6)
    trace = torch.einsum("nii->n", states).real
    assert torch.allclose(trace, torch.ones_like(trace), atol=1e-5)
    assert torch.linalg.eigvalsh(states).min().item() > -1e-5


def test_purity_inputs_fill_the_bloch_ball_and_labels_follow_the_threshold():
    dataset = generate_split(_config("purity", train_size=20000), "train")
    bloch = bloch_vector(dataset.inputs)
    assert torch.linalg.norm(bloch, dim=1).max().item() <= 1.0 + 1e-5
    assert torch.allclose(dataset.metric, purity(dataset.inputs), atol=1e-5)
    assert torch.equal(dataset.labels, (dataset.metric >= PURITY_THRESHOLD).float())
    # Sec. 5.2: the threshold balances the classes; allow 4 binomial sigmas.
    assert abs(dataset.labels.mean().item() - 0.5) < 4 * 0.5 / 20000**0.5


@pytest.mark.parametrize("task", ["bloch_abs_z", "bloch_upper_middle_lower"])
def test_bloch_sphere_states_are_pure_and_rules_are_balanced(task):
    dataset = generate_split(_config(task, train_size=20000), "train")
    assert torch.allclose(purity(dataset.inputs), torch.ones(20000), atol=1e-5)
    z = dataset.metric
    if task == "bloch_abs_z":
        expected = (z.abs() >= 0.5).float()
    else:
        expected = ((z >= 0.5) | ((z >= -0.5) & (z < 0.0))).float()
    assert torch.equal(dataset.labels, expected)
    assert abs(dataset.labels.mean().item() - 0.5) < 4 * 0.5 / 20000**0.5


def test_entanglement_labels_use_the_renyi2_entropy_in_bits():
    dataset = generate_split(_config("entanglement_entropy", train_size=5000), "train")
    reduced = reduced_state_first_qubit(
        # Recover psi from the pure projector |psi><psi| via its leading eigenvector.
        torch.linalg.eigh(dataset.inputs)[1][:, :, -1]
    )
    entropy = renyi2_entropy_bits(reduced)
    assert torch.allclose(entropy, dataset.metric, atol=1e-4)
    assert torch.equal(dataset.labels, (dataset.metric >= 0.3).float())
    assert dataset.metric.max().item() <= 1.0 + 1e-5  # at most 1 bit for one qubit
    assert 0.3 < dataset.labels.mean().item() < 0.7  # paper: roughly balanced


def test_splits_are_deterministic_independent_and_seed_dependent():
    cfg = _config("purity")
    first = generate_split(cfg, "train").inputs
    assert torch.equal(first, generate_split(cfg, "train").inputs)
    assert not torch.equal(first, generate_split(cfg, "validation").inputs)
    assert not torch.equal(
        generate_split(cfg, "validation").inputs, generate_split(cfg, "test").inputs
    )
    other_seed = _config("purity")
    other_seed["seed"] = cfg["seed"] + 1
    assert not torch.equal(first, generate_split(other_seed, "train").inputs)


def test_batch_size_option_splits_the_data():
    loader = build_dataloader(_config("purity", batch_size=128), "train")
    assert next(iter(loader))[0].shape[0] == 128
    assert len(loader) == 8  # ceil(1000 / 128)


def test_polynomial_grid_and_targets():
    cfg = _config("polynomial", target="quartic", grid_points=201)
    dataset = generate_split(cfg, "train")
    assert dataset.inputs.shape == (201,)
    assert dataset.inputs.min().item() == -1.0 and dataset.inputs.max().item() == 1.0
    assert torch.allclose(
        dataset.labels, polynomial_target_values("quartic", dataset.inputs)
    )
    # Fig. 5 caption: the quartic is 3(l+0.8) l (l-0.5)^2 + 0.3, with coefficients
    # [3, -0.6, -1.65, 0.6, 0.3] in descending degree.
    coefficients = torch.tensor([3.0, -0.6, -1.65, 0.6, 0.3])
    powers = dataset.inputs[:, None] ** torch.arange(4, -1, -1)
    assert torch.allclose(powers @ coefficients, dataset.labels, atol=1e-5)
    with pytest.raises(ValueError):
        generate_split(cfg, "validation")


def test_missing_and_unknown_settings_fail_loudly():
    cfg = _config("purity")
    del cfg["dataset"]["val_size"]
    with pytest.raises(KeyError, match="val_size"):
        generate_split(cfg, "validation")
    with pytest.raises(ValueError, match="Unknown task"):
        generate_split(_config("not_a_task"), "train")
    no_threshold = _config("entanglement_entropy")
    del no_threshold["dataset"]["entropy_threshold"]
    with pytest.raises(KeyError, match="entropy_threshold"):
        generate_split(no_threshold, "train")


def test_purity_regression_targets_are_the_continuous_purity():
    dataset = generate_split(_config("purity_regression", train_size=500), "train")
    assert dataset.inputs.shape == (500, 2, 2)
    assert torch.allclose(dataset.labels, purity(dataset.inputs), atol=1e-5)
    assert dataset.labels.min().item() >= 0.5 and dataset.labels.max().item() <= 1.0
    assert len(set(dataset.labels.tolist())) > 400  # continuous, not binary
    with pytest.raises(ValueError, match="only the 'train' split"):
        generate_split(_config("purity_regression"), "test")
