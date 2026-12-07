"""MerLin fidelity kernel (Phase 4): equivalence with the reference permanent kernel."""

from __future__ import annotations

import math

import pytest
import torch

pcvl = pytest.importorskip("perceval")
pytest.importorskip("merlin")

from lib.kernels import KernelSpec, kernel_block, kernel_matrix  # noqa: E402
from lib.kernels_merlin import (  # noqa: E402
    circuit_phases,
    fidelity_kernel,
    inverse_mesh_circuit,
    merlin_kernel_block,
)
from lib.mesh import (  # noqa: E402
    angles_from_embedding,
    full_unitary,
    n_circuit_parameters,
)
from merlin import ComputationSpace  # noqa: E402


def random_embedding(count, n_modes, seed=0, dtype=torch.float64):
    generator = torch.Generator().manual_seed(seed)
    return torch.rand(
        count, n_circuit_parameters(n_modes, n_modes), generator=generator, dtype=dtype
    )


def spec(kind, n_modes, n_photons, complex_dtype=torch.complex128, **kwargs):
    return KernelSpec(
        kind=kind,
        n_modes=n_modes,
        depth=n_modes,
        n_photons=n_photons,
        complex_dtype=complex_dtype,
        **kwargs,
    )


@pytest.mark.parametrize("n_modes", [2, 5, 6, 11, 12])
def test_inverse_circuit_is_adjoint_of_mesh(n_modes):
    embedding = random_embedding(1, n_modes, seed=n_modes)[0]
    circuit = inverse_mesh_circuit(n_modes, n_modes)
    phases = circuit_phases(embedding, n_modes, n_modes)
    parameters = {p.name: p for p in circuit.get_parameters()}
    for position, value in enumerate(phases.tolist()):
        parameters[f"px_{position:05d}"].set_value(value)
    perceval_unitary = torch.as_tensor(
        circuit.compute_unitary(use_symbolic=False), dtype=torch.complex128
    )
    theta, phi = angles_from_embedding(embedding)
    reference = full_unitary(theta, phi, n_modes, n_modes)
    assert torch.allclose(perceval_unitary, reference.conj().T, atol=1e-10)


@pytest.mark.parametrize(
    ("n_modes", "n_photons"),
    [(6, 2), (6, 3), (6, 4), (6, 5), (11, 3), (12, 2), (12, 3), (12, 5)],
)
def test_merlin_kernel_equals_permanent_kernel(n_modes, n_photons):
    left = random_embedding(3, n_modes, seed=1)
    right = random_embedding(4, n_modes, seed=2)
    reference = kernel_block(
        left, right, spec("boson_indistinguishable", n_modes, n_photons)
    )
    merlin = kernel_block(left, right, spec("merlin_fidelity", n_modes, n_photons))
    assert merlin.shape == (3, 4)
    assert merlin.dtype == torch.float64
    assert torch.allclose(merlin, reference, atol=1e-10)


def test_merlin_kernel_float32_matches_float32_reference():
    left = random_embedding(5, 6, seed=3, dtype=torch.float32)
    right = random_embedding(2, 6, seed=4, dtype=torch.float32)
    reference = kernel_block(
        left, right, spec("boson_indistinguishable", 6, 3, torch.complex64)
    )
    merlin = kernel_block(left, right, spec("merlin_fidelity", 6, 3, torch.complex64))
    assert merlin.dtype == torch.float32
    assert torch.allclose(merlin, reference, atol=2e-6)


def test_merlin_gradient_matches_reference():
    weights = torch.rand(4, 4, generator=torch.Generator().manual_seed(9))
    gradients = {}
    for kind in ("boson_indistinguishable", "merlin_fidelity"):
        left = random_embedding(4, 6, seed=5).requires_grad_(True)
        right = random_embedding(4, 6, seed=6).requires_grad_(True)
        (kernel_block(left, right, spec(kind, 6, 3)) * weights).sum().backward()
        gradients[kind] = (left.grad, right.grad)
    for merlin_grad, reference_grad in zip(
        gradients["merlin_fidelity"], gradients["boson_indistinguishable"]
    ):
        assert torch.allclose(merlin_grad, reference_grad, atol=1e-9)


@pytest.mark.parametrize("batch", [1, 5])
def test_batched_unitaries_match_merlin_serial_loop(batch):
    kernel = fidelity_kernel(6, 6, 3, torch.float64, "cpu")
    layer = kernel._quantum_layer
    phases = circuit_phases(random_embedding(batch, 6, seed=13), 6, 6)
    serial = type(layer)._compute_unitary_batch(layer, phases)
    batched = layer._compute_unitary_batch(phases)
    assert batched.shape == serial.shape == (batch, 6, 6)
    assert torch.allclose(batched, serial, atol=1e-12)


def test_symmetric_gram_has_unit_diagonal():
    embedding = random_embedding(7, 6, seed=8)
    gram = kernel_matrix(embedding, None, spec("merlin_fidelity", 6, 2), block_size=3)
    full = kernel_block(embedding, embedding, spec("merlin_fidelity", 6, 2))
    assert torch.allclose(torch.diag(full), torch.ones(7, dtype=full.dtype), atol=1e-10)
    assert torch.allclose(gram, full, atol=1e-10)


def test_kernel_uses_fock_space_threshold_detectors_and_input_state():
    kernel = fidelity_kernel(12, 12, 3, torch.float64, "cpu")
    assert kernel.computation_space is ComputationSpace.FOCK
    assert kernel.force_psd is False
    assert kernel.input_state == [1, 1, 1] + [0] * 9
    detectors = kernel.experiment.detectors
    assert len(detectors) == 12
    assert all(detector.max_detections == 1 for detector in detectors)


@pytest.mark.parametrize("n_photons", [2, 3])
def test_transmittance_follows_merlin_overlap_definition(n_photons):
    # With loss, MerLin's FidelityKernel returns sum_k p(k | x1, x2) w(k), where w is
    # the lossy click distribution of the input state (LOG.md, Phase 4 amendment).
    # At x1 = x2 the composed circuit is the identity, so every surviving subset of
    # j photons gives a distinct click pattern with probability eta^j (1-eta)^(n-j).
    eta = 0.7
    lossy_spec = spec(
        "merlin_fidelity", 6, n_photons, merlin_noise=(("transmittance", eta),)
    )
    embedding = random_embedding(3, 6, seed=10)
    expected_diagonal = sum(
        math.comb(n_photons, j) * (eta**j * (1 - eta) ** (n_photons - j)) ** 2
        for j in range(n_photons + 1)
    )
    diagonal = torch.diag(kernel_block(embedding, embedding, lossy_spec))
    assert torch.allclose(
        diagonal, torch.full_like(diagonal, expected_diagonal), atol=1e-10
    )
    # Not the hardware coincidence probability eta^n K.
    right = random_embedding(3, 6, seed=11)
    ideal = kernel_block(embedding, right, spec("merlin_fidelity", 6, n_photons))
    lossy = kernel_block(embedding, right, lossy_spec)
    assert not torch.allclose(lossy, eta**n_photons * ideal, atol=1e-6)


def test_indistinguishability_keeps_unit_self_overlap():
    embedding = random_embedding(3, 6, seed=12)
    noisy_spec = spec(
        "merlin_fidelity", 6, 3, merlin_noise=(("indistinguishability", 0.8),)
    )
    diagonal = torch.diag(kernel_block(embedding, embedding, noisy_spec))
    assert torch.allclose(diagonal, torch.ones_like(diagonal), atol=1e-10)


def test_noise_fields_change_cache_key_and_unit_diagonal_flag():
    noisy = spec("merlin_fidelity", 6, 2, merlin_noise=(("indistinguishability", 0.9),))
    assert not noisy.has_unit_diagonal
    assert spec("merlin_fidelity", 6, 2).has_unit_diagonal
    assert fidelity_kernel(6, 6, 2, torch.float64, "cpu") is not fidelity_kernel(
        6, 6, 2, torch.float64, "cpu", (("indistinguishability", 0.9),)
    )


def test_spec_rejects_non_merlin_imperfections():
    with pytest.raises(ValueError, match="merlin_noise"):
        spec("boson_indistinguishable", 6, 2, merlin_noise=(("g2", 0.01),))
    with pytest.raises(ValueError, match="merlin_fidelity"):
        spec("merlin_fidelity", 6, 2, phase_noise=0.01)
    with pytest.raises(ValueError, match="Unknown MerLin noise"):
        merlin_kernel_block(
            random_embedding(1, 6),
            random_embedding(1, 6),
            n_modes=6,
            depth=6,
            n_photons=2,
            merlin_noise=(("not_a_field", 0.1),),
        )
