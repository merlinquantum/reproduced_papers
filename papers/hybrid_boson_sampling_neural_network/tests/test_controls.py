"""Phase 5 fair controls B2-B4: kernels, parameter matching and config wiring.

B3 (``gaussian_embedding``) and B4 (``boson_distinguishable``) must differ from the
photonic model only in the kernel map; B2 must have the paper NN's architecture.
"""

from __future__ import annotations

import itertools
from copy import deepcopy

import numpy as np
import pytest
import torch
from common import PROJECT_DIR, load_runtime_ready_config
from lib.kernels import KernelSpec, kernel_block
from lib.mesh import angles_from_embedding, full_unitary, n_circuit_parameters
from lib.models import (
    EmbeddingNetwork,
    MLPClassifier,
    PaperNNClassifier,
    count_parameters,
)
from lib.training import median_gamma

from runtime_lib.config import deep_update, load_config
from runtime_lib.dtypes import resolve_config_dtypes

DATASETS = ("ionosphere", "spambase", "mnist", "fashion_mnist")
# (d_raw, n_modes, n_classes) per dataset, as in the Phase 5 plan.
SHAPES = {
    "ionosphere": (34, 6, 2),
    "spambase": (57, 11, 2),
    "mnist": (784, 12, 10),
    "fashion_mnist": (784, 12, 10),
}


def overlay(name: str) -> dict:
    cfg = deep_update(
        deepcopy(load_runtime_ready_config()),
        load_config(PROJECT_DIR / "configs" / name),
    )
    return resolve_config_dtypes(cfg)


def _real_permanent(matrix: np.ndarray) -> float:
    n = matrix.shape[0]
    return sum(
        np.prod([matrix[i, perm[i]] for i in range(n)])
        for perm in itertools.permutations(range(n))
    )


@pytest.mark.parametrize("n_photons", [2, 3])
def test_distinguishable_kernel_is_permanent_of_squared_moduli(n_photons):
    generator = torch.Generator().manual_seed(n_photons)
    embedding = torch.rand(
        2, n_circuit_parameters(5, 5), generator=generator, dtype=torch.float64
    )
    theta, phi = angles_from_embedding(embedding)
    overlap = (
        full_unitary(theta[0], phi[0], 5, 5).conj().T
        @ full_unitary(theta[1], phi[1], 5, 5)
    )[:n_photons, :n_photons].numpy()
    expected = _real_permanent(np.abs(overlap) ** 2)
    spec = KernelSpec(
        kind="boson_distinguishable",
        n_modes=5,
        depth=5,
        n_photons=n_photons,
        complex_dtype=torch.complex128,
    )
    value = kernel_block(embedding[:1], embedding[1:], spec).item()
    assert value == pytest.approx(expected, abs=1e-12)


@pytest.mark.parametrize(
    "kind,gamma", [("gaussian_embedding", 0.5), ("boson_distinguishable", None)]
)
def test_control_kernels_pass_gradients_to_the_network(kind, gamma):
    from lib.kernels import blockwise_kernel_mse

    network = EmbeddingNetwork(4, n_circuit_parameters(5, 5)).double()
    features = torch.rand(7, 4, generator=torch.Generator().manual_seed(0)).double()
    labels = torch.tensor([0, 1, 0, 1, 1, 0, 1])
    spec = KernelSpec(
        kind=kind,
        n_modes=5,
        depth=5,
        n_photons=2,
        complex_dtype=torch.complex128,
        gamma=gamma,
    )
    blockwise_kernel_mse(network(features), labels, spec, block_size=3)
    gradients = [parameter.grad for parameter in network.parameters()]
    assert all(grad is not None and torch.isfinite(grad).all() for grad in gradients)
    assert any(grad.abs().sum() > 0 for grad in gradients)


def test_median_gamma_is_inverse_median_squared_distance():
    points = torch.tensor([[0.0, 0.0], [1.0, 0.0], [0.0, 2.0]], dtype=torch.float64)
    # Squared distances 1, 4, 5: median 4.
    assert median_gamma(points) == pytest.approx(0.25)
    with pytest.raises(ValueError):
        median_gamma(torch.zeros(3, 2, dtype=torch.float64))


@pytest.mark.parametrize("dataset", DATASETS)
def test_parameter_matching(dataset):
    d_raw, n_modes, n_classes = SHAPES[dataset]
    d = n_circuit_parameters(n_modes, n_modes)
    # Photonic model and B3 share this network exactly.
    assert count_parameters(EmbeddingNetwork(d_raw, d)) == d_raw * d + d
    extra = d * n_classes + n_classes
    for classifier in (PaperNNClassifier, MLPClassifier):
        assert (
            count_parameters(classifier(d_raw, d, n_classes)) == d_raw * d + d + extra
        )


@pytest.mark.parametrize("dataset", DATASETS)
@pytest.mark.parametrize(
    "control,kind",
    [("gaussian", "gaussian_embedding"), ("distinguishable", "boson_distinguishable")],
)
def test_control_configs_match_the_photonic_protocol(dataset, control, kind):
    from lib.runner import candidates

    original = overlay(f"table1_{dataset}_original.json")
    cfg = overlay(f"control_{dataset}_{control}.json")
    assert cfg["model"]["kernel"] == kind
    for section in ("dataset", "training"):
        assert cfg[section] == original[section], section
    assert cfg["seed"] == original["seed"]
    assert cfg["experiment"]["n_runs"] == original["experiment"]["n_runs"] == 5
    assert cfg["evaluation"]["tune_c"] == original["evaluation"]["tune_c"]
    assert cfg["evaluation"]["svm_c"] == original["evaluation"]["svm_c"] == 1.0
    for key in ("n_modes", "depth", "hidden_dims"):
        assert cfg["model"][key] == original["model"][key], key
    units = candidates(cfg)
    if control == "distinguishable":
        assert cfg["model"]["n_photons"] == original["model"]["n_photons"]
        assert len(units) == 25
    else:
        assert len(units) == 5
