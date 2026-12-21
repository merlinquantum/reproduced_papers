"""Permanent kernels: correctness against brute force and Perceval, gradients, noise models."""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest
import torch
from lib.kernels import (
    KernelSpec,
    blockwise_kernel_mse,
    kernel_block,
    kernel_matrix,
    partial_distinguishability_probability,
    permanent,
    sample_shots,
)
from lib.mesh import angles_from_embedding, full_unitary, n_circuit_parameters


def brute_permanent(matrix: np.ndarray) -> complex:
    n = matrix.shape[0]
    return sum(
        np.prod([matrix[i, perm[i]] for i in range(n)])
        for perm in itertools.permutations(range(n))
    )


def spec(
    kind="boson_indistinguishable", n_modes=5, n_photons=3, **kwargs
) -> KernelSpec:
    return KernelSpec(
        kind=kind,
        n_modes=n_modes,
        depth=n_modes,
        n_photons=n_photons,
        complex_dtype=torch.complex128,
        **kwargs,
    )


def random_embedding(count, n_modes, seed=0):
    generator = torch.Generator().manual_seed(seed)
    return torch.rand(
        count,
        n_circuit_parameters(n_modes, n_modes),
        generator=generator,
        dtype=torch.float64,
    )


@pytest.mark.parametrize("n", [1, 2, 3, 4, 5])
def test_ryser_matches_brute_force(n):
    rng = np.random.default_rng(n)
    matrix = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
    ours = permanent(torch.as_tensor(matrix)).item()
    assert abs(ours - brute_permanent(matrix)) < 1e-9 * max(1.0, abs(ours))


def test_kernel_equals_full_unitary_amplitude():
    embedding = random_embedding(2, 5)
    theta, phi = angles_from_embedding(embedding)
    unitary_i = full_unitary(theta[0], phi[0], 5, 5)
    unitary_j = full_unitary(theta[1], phi[1], 5, 5)
    overlap = (unitary_i.conj().T @ unitary_j)[:3, :3].numpy()
    expected = abs(brute_permanent(overlap)) ** 2
    value = kernel_block(embedding[:1], embedding[1:], spec()).item()
    assert value == pytest.approx(expected, abs=1e-12)


def test_kernel_matches_perceval_slos():
    pcvl = pytest.importorskip("perceval")
    embedding = random_embedding(2, 5, seed=7)
    theta, phi = angles_from_embedding(embedding)
    unitary_i = full_unitary(theta[0], phi[0], 5, 5)
    unitary_j = full_unitary(theta[1], phi[1], 5, 5)
    total = (unitary_i.conj().T @ unitary_j).numpy()
    state = pcvl.BasicState([1, 1, 1, 0, 0])
    backend = pcvl.SLOSBackend()
    backend.set_circuit(pcvl.Unitary(pcvl.Matrix(total)))
    backend.set_input_state(state)
    expected = backend.probability(state)
    value = kernel_block(embedding[:1], embedding[1:], spec()).item()
    assert value == pytest.approx(expected, abs=1e-10)


def test_kernel_matrix_properties():
    embedding = random_embedding(9, 5, seed=2)
    gram = kernel_matrix(embedding, None, spec(), block_size=4)
    assert torch.allclose(gram, gram.T)
    assert torch.allclose(torch.diag(gram), torch.ones(9, dtype=torch.float64))
    assert gram.min() >= 0 and gram.max() <= 1 + 1e-12
    full = kernel_block(embedding, embedding, spec())
    assert torch.allclose(gram, full.to(torch.float64), atol=1e-12)


def test_rectangular_kernel_matrix_matches_block():
    left, right = random_embedding(5, 5, seed=3), random_embedding(7, 5, seed=4)
    assert torch.allclose(
        kernel_matrix(left, right, spec(), block_size=3),
        kernel_block(left, right, spec()),
        atol=1e-12,
    )


def test_single_photon_kernels_coincide():
    embedding = random_embedding(4, 5, seed=5)
    indistinguishable = kernel_block(embedding, embedding, spec(n_photons=1))
    distinguishable = kernel_block(
        embedding, embedding, spec(kind="boson_distinguishable", n_photons=1)
    )
    assert torch.allclose(indistinguishable, distinguishable, atol=1e-12)


def test_partial_distinguishability_limits():
    rng = np.random.default_rng(0)
    matrices = torch.as_tensor(
        rng.normal(size=(6, 3, 3)) + 1j * rng.normal(size=(6, 3, 3))
    )
    assert torch.allclose(
        partial_distinguishability_probability(matrices, 1.0),
        permanent(matrices).abs() ** 2,
        atol=1e-10,
    )
    assert torch.allclose(
        partial_distinguishability_probability(matrices, 0.0),
        permanent(matrices.abs() ** 2).real,
        atol=1e-10,
    )


def test_blockwise_gradient_matches_dense_autograd():
    labels = torch.tensor([0, 1, 0, 2, 1, 1, 0])
    base = random_embedding(7, 5, seed=11).requires_grad_(True)

    def dense_loss(embedding):
        gram = kernel_block(embedding, embedding, spec())
        eye = torch.eye(7, dtype=gram.dtype)
        gram = gram * (1 - eye) + eye
        targets = (labels[:, None] == labels[None, :]).to(gram.dtype)
        return torch.mean((gram - targets) ** 2)

    expected_loss = dense_loss(base)
    expected_loss.backward()
    expected_grad = base.grad.clone()

    base.grad = None
    loss = blockwise_kernel_mse(base * 1.0, labels, spec(), block_size=3)
    assert loss == pytest.approx(expected_loss.item(), abs=1e-12)
    assert torch.allclose(base.grad, expected_grad, atol=1e-12)


def test_shot_noise_is_unbiased():
    generator = torch.Generator().manual_seed(0)
    probabilities = torch.full((200, 200), 0.3, dtype=torch.float64)
    estimate = sample_shots(probabilities, 100, generator)
    assert estimate.mean().item() == pytest.approx(0.3, abs=0.005)
    assert estimate.var().item() == pytest.approx(0.3 * 0.7 / 100, rel=0.05)


def test_loss_reduces_kernel_and_breaks_unit_diagonal():
    embedding = random_embedding(4, 5, seed=8)
    lossy = spec(tbu_loss=0.01)
    assert not lossy.has_unit_diagonal
    gram = kernel_matrix(embedding, None, lossy, block_size=8)
    ideal = kernel_matrix(embedding, None, spec(), block_size=8)
    assert torch.all(gram <= ideal + 1e-12)
    assert torch.all(torch.diag(gram) < 1.0)


def test_phase_noise_draws_differ_per_entry():
    embedding = random_embedding(1, 5, seed=9).repeat(3, 1)
    noisy = spec(phase_noise=0.05)
    generator = torch.Generator().manual_seed(1)
    block = kernel_block(embedding, embedding, noisy, generator)
    off_diagonal = block[~torch.eye(3, dtype=torch.bool)]
    assert off_diagonal.unique().numel() > 1
    assert torch.all(off_diagonal < 1.0)


def test_gaussian_kernel():
    embedding = random_embedding(3, 5, seed=10)
    gaussian = spec(kind="gaussian_embedding", gamma=0.5)
    block = kernel_block(embedding, embedding, gaussian)
    expected = torch.exp(-0.5 * torch.cdist(embedding, embedding) ** 2)
    assert torch.allclose(block, expected)


def test_fock_dimension_helper_consistency():
    assert math.comb(12 + 5 - 1, 5) == 4368
