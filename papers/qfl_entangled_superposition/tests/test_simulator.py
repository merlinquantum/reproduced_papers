from __future__ import annotations

import math

import pytest
import torch
from lib import simulator as sim

C128 = torch.complex128


def basis_state(bits):
    state = torch.zeros(1, 2, 2, 2, 2, dtype=C128)
    state[(0, *bits)] = 1.0
    return state


def test_single_qubit_gate_acts_on_requested_qubit():
    x_gate = sim.pauli_x(C128, torch.device("cpu"))
    out = sim.apply_single_qubit(basis_state((0, 0, 0, 0)), x_gate, 1)
    assert out[0, 0, 1, 0, 0].abs().item() == pytest.approx(1.0)


def test_cnot_flips_target_only_when_control_set():
    flipped = sim.apply_cnot(basis_state((1, 0, 0, 0)), 0, 2)
    assert flipped[0, 1, 0, 1, 0].abs().item() == pytest.approx(1.0)
    untouched = sim.apply_cnot(basis_state((0, 0, 0, 0)), 0, 2)
    assert untouched[0, 0, 0, 0, 0].abs().item() == pytest.approx(1.0)


def test_controlled_identity_is_identity():
    state = sim.encode_images(torch.rand(3, 4, 4, dtype=torch.float64), C128)
    identity = torch.eye(2, dtype=C128)
    out = sim.apply_controlled(state, identity, 1, 2)
    assert torch.allclose(out, state)


def test_z_expectations_of_basis_state():
    z = sim.z_expectations(basis_state((1, 0, 0, 0)))
    assert z.tolist() == [[-1.0, 1.0, 1.0, 1.0]]


def test_zero_image_encodes_ground_state_and_pi_pulse_flips_qubit():
    zero = sim.encode_images(torch.zeros(1, 4, 4, dtype=torch.float64), C128)
    assert zero[0, 0, 0, 0, 0].abs().item() == pytest.approx(1.0)
    image = torch.zeros(1, 4, 4, dtype=torch.float64)
    image[0, 2, 0] = 1.0  # Rx(pi) on qubit 2
    z = sim.z_expectations(sim.encode_images(image, C128))
    assert z[0, 2].item() == pytest.approx(-1.0)
    assert z[0, [0, 1, 3]].tolist() == pytest.approx([1.0, 1.0, 1.0])


def test_encoded_state_is_normalised():
    state = sim.encode_images(torch.rand(5, 4, 4, dtype=torch.float64), C128)
    norms = (state.abs() ** 2).reshape(5, -1).sum(dim=1)
    assert torch.allclose(norms, torch.ones(5, dtype=torch.float64))


def test_universal_matrix_is_unitary():
    angles = torch.rand(4, 3, dtype=torch.float64) * 2 * math.pi
    matrices = sim.universal_single_qubit_matrix(angles, C128)
    eye = torch.eye(2, dtype=C128).expand(4, 2, 2)
    assert torch.allclose(matrices @ matrices.conj().transpose(-1, -2), eye, atol=1e-12)


def test_entropy_of_product_and_bell_state():
    assert sim.entanglement_entropy(basis_state((0, 0, 0, 0)))[
        0
    ].item() == pytest.approx(0.0, abs=1e-9)
    hadamard = torch.tensor([[1, 1], [1, -1]], dtype=C128) / math.sqrt(2)
    bell = sim.apply_single_qubit(basis_state((0, 0, 0, 0)), hadamard, 1)
    bell = sim.apply_cnot(bell, 1, 2)  # entangles the {0,1} half with the {2,3} half
    assert sim.entanglement_entropy(bell)[0].item() == pytest.approx(
        math.log(2), abs=1e-6
    )


def test_fidelity_identical_and_orthogonal():
    a, b = basis_state((0, 0, 0, 0)), basis_state((1, 0, 0, 0))
    assert sim.state_fidelity(a, a).item() == pytest.approx(1.0)
    assert sim.state_fidelity(a, b).item() == pytest.approx(0.0)


def test_wrong_image_shape_rejected():
    with pytest.raises(ValueError):
        sim.encode_images(torch.zeros(1, 3, 4), C128)


def test_quadrant_mapping_groups_2x2_blocks():
    image = torch.arange(16, dtype=torch.float64).reshape(1, 4, 4)
    grouped = sim.pixels_per_qubit(image, "quadrants")
    assert grouped[0].tolist() == [
        [0, 1, 4, 5],
        [2, 3, 6, 7],
        [8, 9, 12, 13],
        [10, 11, 14, 15],
    ]
    assert torch.equal(sim.pixels_per_qubit(image, "rows"), image)


def test_quadrant_encoding_flips_qubit_of_its_block():
    image = torch.zeros(1, 4, 4, dtype=torch.float64)
    image[0, 2, 2] = 1.0  # first pixel of the bottom-right block -> Rx(pi) on qubit 3
    z = sim.z_expectations(sim.encode_images(image, C128, "quadrants"))
    assert z[0].tolist() == pytest.approx([1.0, 1.0, 1.0, -1.0])


def test_unknown_pixel_mapping_raises():
    with pytest.raises(ValueError):
        sim.pixels_per_qubit(torch.zeros(1, 4, 4), "diagonal")


def test_two_qubit_basis_probabilities():
    probabilities = sim.two_qubit_basis_probabilities(basis_state((1, 0, 1, 1)))
    assert probabilities.tolist() == [[0.0, 0.0, 1.0, 0.0]]
    random_state = sim.encode_images(torch.rand(3, 4, 4, dtype=torch.float64), C128)
    sums = sim.two_qubit_basis_probabilities(random_state).sum(dim=1)
    assert torch.allclose(sums, torch.ones(3, dtype=torch.float64))
