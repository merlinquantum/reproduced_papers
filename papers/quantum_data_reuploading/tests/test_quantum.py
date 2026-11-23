"""Checks of the density-matrix code against the paper's own equations."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from common import PROJECT_DIR  # noqa: F401  (puts the project on sys.path)
from lib.data import renyi2_entropy_bits
from lib.models import (
    FullReuploadModel,
    RestrictedReuploadModel,
    hermitian_from_real_parameters,
)
from lib.quantum import (
    batched_kron,
    bloch_vector,
    density_from_bloch,
    density_from_statevectors,
    pauli_matrices,
    purity,
    reduced_state_first_qubit,
    restricted_layer,
    reupload_layer,
    signal_state_density,
    single_parameter_input_density,
)

DTYPE = torch.float64


def _random_unitary(dimension: int, seed: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    parameters = torch.randn(dimension * dimension, generator=generator, dtype=DTYPE)
    return torch.linalg.matrix_exp(
        1j * hermitian_from_real_parameters(parameters, dimension)
    )


def _random_bloch(count: int, seed: int, radius: float = 1.0) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    vectors = torch.randn(count, 3, generator=generator, dtype=DTYPE)
    return radius * vectors / torch.linalg.norm(vectors, dim=1, keepdim=True)


def test_hermitian_parameterization_is_hermitian_with_full_freedom():
    parameters = torch.randn(16, dtype=DTYPE)
    hermitian = hermitian_from_real_parameters(parameters, 4)
    assert torch.allclose(hermitian, hermitian.conj().T)
    assert torch.linalg.matrix_rank(hermitian).item() == 4
    unitary = torch.linalg.matrix_exp(1j * hermitian)
    assert torch.allclose(unitary @ unitary.conj().T, torch.eye(4, dtype=unitary.dtype))
    with pytest.raises(ValueError):
        hermitian_from_real_parameters(torch.randn(15, dtype=DTYPE), 4)


def test_reupload_layer_returns_valid_density_matrices():
    signal = density_from_bloch(_random_bloch(8, 0, radius=0.7))
    inputs = density_from_statevectors(
        torch.nn.functional.normalize(torch.randn(8, 4, dtype=torch.complex128), dim=1)
    )
    updated = reupload_layer(signal, inputs, _random_unitary(8, 1))
    assert updated.shape == (8, 2, 2)
    assert torch.allclose(
        torch.einsum("nii->n", updated).real, torch.ones(8, dtype=DTYPE)
    )
    assert torch.allclose(updated, updated.conj().transpose(1, 2))
    assert torch.linalg.eigvalsh(updated).min().item() > -1e-10


def test_identity_unitary_leaves_the_signal_unchanged():
    signal = density_from_bloch(_random_bloch(5, 2, radius=0.5))
    inputs = density_from_bloch(_random_bloch(5, 3))
    updated = reupload_layer(signal, inputs, torch.eye(4, dtype=torch.complex128))
    assert torch.allclose(updated, signal)


@pytest.mark.parametrize("delta", [0.05, 0.4, 1.3])
def test_weak_upload_channel_matches_eq_17(delta):
    """Phi(tau) = cos^2(d) tau + sin^2(d) S tau S - i cos(d) sin(d) lambda [S, tau]."""
    _, sigma_x, _, sigma_z = pauli_matrices(DTYPE, "cpu")
    signal = density_from_bloch(_random_bloch(6, 4, radius=0.8))
    inputs = density_from_bloch(_random_bloch(6, 5, radius=0.9))
    # Upload gate of Eq. (13) with S = X on the signal and W = Z on the input.
    unitary = torch.linalg.matrix_exp(-1j * delta * torch.kron(sigma_x, sigma_z))
    updated = reupload_layer(signal, inputs, unitary)

    lam = torch.einsum("nij,ji->n", inputs, sigma_z).real[:, None, None]
    commutator = sigma_x @ signal - signal @ sigma_x
    expected = (
        np.cos(delta) ** 2 * signal
        + np.sin(delta) ** 2 * (sigma_x @ signal @ sigma_x)
        - 1j * np.cos(delta) * np.sin(delta) * lam * commutator
    )
    assert torch.allclose(updated, expected, atol=1e-12)


def test_restricted_layer_scales_y_and_z_components_by_lambda():
    """Eqs. (1)-(4): after the signal gate, r -> (r_x, lambda r_y, lambda r_z)."""
    lambdas = torch.linspace(-0.9, 0.9, 7, dtype=DTYPE)
    signal = density_from_bloch(_random_bloch(7, 6, radius=0.85))
    signal_unitary = _random_unitary(2, 7)
    rotated = signal_unitary @ signal @ signal_unitary.conj().T
    before = bloch_vector(rotated)

    after = bloch_vector(
        restricted_layer(
            signal, single_parameter_input_density(lambdas), signal_unitary
        )
    )
    expected = torch.stack(
        [before[:, 0], lambdas * before[:, 1], lambdas * before[:, 2]], dim=1
    )
    assert torch.allclose(after, expected, atol=1e-12)


def test_input_family_matches_eq_1():
    lambdas = torch.tensor([-0.6, 0.0, 0.8], dtype=DTYPE)
    density = single_parameter_input_density(lambdas)
    t = torch.sqrt((lambdas + 1.0) / 2.0)
    ket = torch.stack([t, torch.sqrt(1.0 - t**2)], dim=1).to(torch.complex128)
    assert torch.allclose(density, density_from_statevectors(ket), atol=1e-12)
    _, _, _, sigma_z = pauli_matrices(DTYPE, "cpu")
    assert torch.allclose(
        torch.einsum("nij,ji->n", density, sigma_z).real, lambdas, atol=1e-12
    )


@pytest.mark.parametrize("layers", [1, 2, 3, 4])
def test_restricted_model_output_is_a_polynomial_of_degree_at_most_L(layers):
    """Sec. 3.1: the output is a polynomial of degree at most L in lambda."""
    torch.manual_seed(layers)
    model = RestrictedReuploadModel(layers, "zero", DTYPE)
    grid = torch.linspace(-1.0, 1.0, 101, dtype=DTYPE)
    with torch.no_grad():
        outputs = model(grid).numpy()
    fitted = np.polyval(np.polyfit(grid.numpy(), outputs, layers), grid.numpy())
    assert np.abs(outputs - fitted).max() < 1e-9


def test_signal_state_density_choices():
    zero = signal_state_density("zero", 2, DTYPE, "cpu")
    plus = signal_state_density("plus", 2, DTYPE, "cpu")
    assert torch.allclose(
        bloch_vector(zero), torch.tensor([[0.0, 0.0, 1.0]] * 2, dtype=DTYPE)
    )
    assert torch.allclose(
        bloch_vector(plus), torch.tensor([[1.0, 0.0, 0.0]] * 2, dtype=DTYPE)
    )
    with pytest.raises(ValueError):
        signal_state_density("minus", 1, DTYPE, "cpu")


def test_full_model_shapes_parameter_count_and_gradients():
    model = FullReuploadModel(
        input_dimension=4, layers=3, initial_state="zero", dtype=torch.float32
    )
    # 3 layers of an 8 x 8 Hermitian generator (64 real parameters) + w (3) + b (1).
    assert model.parameter_count() == 3 * 64 + 3 + 1
    states = density_from_statevectors(
        torch.nn.functional.normalize(torch.randn(5, 4, dtype=torch.complex64), dim=1)
    )
    output = model(states)
    assert output.shape == (5,)
    output.sum().backward()
    assert all(
        parameter.grad is not None and torch.isfinite(parameter.grad).all()
        for parameter in model.parameters()
    )


def test_single_layer_full_model_is_a_single_copy_vqc_expectation():
    """Remark 2: L = 1 is a single-copy model, linear in the input state."""
    torch.manual_seed(0)
    model = FullReuploadModel(2, 1, "zero", DTYPE)
    first = density_from_bloch(_random_bloch(3, 8, radius=0.6))
    second = density_from_bloch(_random_bloch(3, 9, radius=0.6))
    with torch.no_grad():
        mixed = 0.3 * model(first) + 0.7 * model(second)
        direct = model(0.3 * first + 0.7 * second)
    assert torch.allclose(mixed, direct, atol=1e-10)


def test_renyi2_entropy_of_product_and_bell_states():
    product = torch.tensor([[1, 0, 0, 0]], dtype=torch.complex128)
    bell = torch.tensor([[1, 0, 0, 1]], dtype=torch.complex128) / 2**0.5
    entropies = renyi2_entropy_bits(
        reduced_state_first_qubit(torch.cat([product, bell]))
    )
    assert torch.allclose(entropies, torch.tensor([0.0, 1.0], dtype=DTYPE), atol=1e-12)


def test_batched_kron_matches_torch_kron():
    left = density_from_bloch(_random_bloch(2, 10))
    right = density_from_bloch(_random_bloch(2, 11))
    batched = batched_kron(left, right)
    for index in range(2):
        assert torch.allclose(batched[index], torch.kron(left[index], right[index]))
    assert torch.allclose(purity(left), torch.ones(2, dtype=DTYPE))
