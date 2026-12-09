from __future__ import annotations

import math

import pytest
import torch
from common import PROJECT_DIR  # noqa: F401  (puts the repository root on sys.path)
from lib.circuits import (
    build_circuit,
    expectation_and_gradient,
    product_ry_state,
    random_layers_state,
    run_circuit,
    sample_rotation_axes,
    sample_uniform_angles,
    sqrt_hadamard_state,
)
from lib.observables import (
    ground_state_energy,
    heisenberg_ring_matrix,
    zz_diagonal,
)
from lib.statevector import (
    AXIS_X,
    AXIS_Y,
    cz_ladder_signs,
    expectation_values,
    pauli_matrices,
    rotation_gates,
)

DTYPE = torch.float64
DEVICE = torch.device("cpu")


def _sampled(num_trials, num_layers, num_qubits, seed):
    generator = torch.Generator().manual_seed(seed)
    axes = sample_rotation_axes(num_trials, num_layers, num_qubits, generator)
    angles = sample_uniform_angles(num_trials, num_layers, num_qubits, generator, DTYPE)
    return axes, angles


def _circuit(
    structure,
    init,
    *,
    num_trials=5,
    num_qubits=3,
    num_blocks=2,
    block_depth=3,
    angle_scale=1.0,
    block_order="forward_then_adjoint",
    seed=0,
):
    axes, angles = _sampled(num_trials, 2 * num_blocks * block_depth, num_qubits, seed)
    return build_circuit(
        structure=structure,
        init=init,
        num_blocks=num_blocks,
        block_depth=block_depth,
        sampled_axes=axes,
        sampled_angles=angles,
        angle_scale=angle_scale,
        block_order=block_order,
    )


def test_rotation_gate_matches_matrix_exponential():
    paulis = pauli_matrices(torch.complex128, DEVICE)
    axes = torch.tensor([0, 1, 2])
    angles = torch.tensor([0.3, 1.1, 2.5], dtype=DTYPE)
    for angle_scale in (1.0, 0.5):
        gates = rotation_gates(axes, angles, paulis, angle_scale)
        for index in range(3):
            expected = torch.linalg.matrix_exp(
                -1j * angle_scale * angles[index] * paulis[axes[index]]
            )
            assert torch.allclose(gates[index], expected, atol=1e-12)


def test_cz_ladder_matches_explicit_product_for_three_qubits():
    cz = torch.diag(torch.tensor([1.0, 1.0, 1.0, -1.0], dtype=DTYPE))
    identity = torch.eye(2, dtype=DTYPE)
    explicit = torch.kron(cz, identity) @ torch.kron(identity, cz)
    assert torch.equal(cz_ladder_signs(3, DTYPE, DEVICE), torch.diagonal(explicit))


@pytest.mark.parametrize(
    "block_order", ["forward_then_adjoint", "adjoint_then_forward"]
)
def test_identity_block_circuit_is_the_identity(block_order):
    circuit = _circuit("mirrored", "identity_block", block_order=block_order)
    input_state = random_layers_state(
        5, 3, 2, 1.0, torch.Generator().manual_seed(7), DTYPE, DEVICE
    )
    output_state = run_circuit(circuit, input_state)
    assert torch.allclose(output_state, input_state, atol=1e-10)


def test_zero_initialized_mirrored_circuit_is_the_identity():
    circuit = _circuit("mirrored", "zeros")
    input_state = random_layers_state(
        5, 3, 2, 1.0, torch.Generator().manual_seed(7), DTYPE, DEVICE
    )
    assert torch.allclose(run_circuit(circuit, input_state), input_state, atol=1e-12)


def test_identity_block_requires_mirrored_structure():
    with pytest.raises(ValueError, match="mirrored"):
        _circuit("plain", "identity_block")


@pytest.mark.parametrize(
    ("structure", "init", "angle_scale"),
    [
        ("plain", "random", 1.0),
        ("mirrored", "random", 0.5),
        ("mirrored", "identity_block", 1.0),
    ],
)
@pytest.mark.parametrize("observable_kind", ["zz", "heisenberg"])
def test_adjoint_gradient_matches_autograd(
    structure, init, angle_scale, observable_kind
):
    num_qubits = 3
    circuit = _circuit(structure, init, angle_scale=angle_scale, seed=3)
    input_state = random_layers_state(
        5, num_qubits, 2, angle_scale, torch.Generator().manual_seed(11), DTYPE, DEVICE
    )
    if observable_kind == "zz":
        observable = zz_diagonal(num_qubits, (0, 1), DTYPE, DEVICE)
    else:
        observable = heisenberg_ring_matrix(num_qubits, 1.0, 1.0, DTYPE, DEVICE)

    expectation, gradient = expectation_and_gradient(circuit, input_state, observable)

    circuit.angles.requires_grad_(True)
    autograd_expectation = expectation_values(
        run_circuit(circuit, input_state), observable
    )[:, 0]
    (autograd_gradient,) = torch.autograd.grad(
        autograd_expectation.sum(), circuit.angles
    )

    assert torch.allclose(expectation, autograd_expectation.detach(), atol=1e-10)
    assert torch.allclose(gradient, autograd_gradient, atol=1e-10)


def test_first_gate_gradient_of_identity_block_is_shallow_and_analytic():
    """With the rest of the circuit equal to the identity, the first gate sees
    dE/dtheta = i <psi|[V, Z0 Z1]|psi>. For psi = RY(pi/4)^n |0> this is
    -2 <X><Z> = -1 for V = Y and 0 for V = X or Z, for any number of qubits.
    """
    for num_qubits in (2, 5):
        num_trials = 30
        circuit = _circuit(
            "mirrored",
            "identity_block",
            num_trials=num_trials,
            num_qubits=num_qubits,
            num_blocks=1,
            block_depth=4,
            seed=5,
        )
        input_state = product_ry_state(
            num_trials, num_qubits, math.pi / 4, DTYPE, DEVICE
        )
        observable = zz_diagonal(num_qubits, (0, 1), DTYPE, DEVICE)
        _, gradient = expectation_and_gradient(circuit, input_state, observable)
        expected = torch.where(circuit.axes[:, 0, 0] == AXIS_Y, -1.0, 0.0).to(DTYPE)
        assert torch.allclose(gradient[:, 0, 0], expected, atol=1e-10)


def test_heisenberg_ring_is_hermitian_with_known_polarized_eigenvalue():
    num_qubits, coupling_j, field_h = 4, 1.0, 1.0
    hamiltonian = heisenberg_ring_matrix(num_qubits, coupling_j, field_h, DTYPE, DEVICE)
    assert torch.allclose(hamiltonian, hamiltonian.conj().T)
    # |0000>: every bond contributes J (only ZZ survives) and every site h.
    all_up = torch.zeros(2**num_qubits, dtype=torch.complex128)
    all_up[0] = 1
    expected = (coupling_j + field_h) * num_qubits
    assert torch.allclose(hamiltonian @ all_up, expected * all_up)
    assert ground_state_energy(hamiltonian) <= expected


def test_gate_fusion_size_does_not_change_states_or_gradients():
    num_qubits = 5
    circuit = _circuit("mirrored", "random", num_qubits=num_qubits, seed=9)
    input_state = random_layers_state(
        5, num_qubits, 2, 1.0, torch.Generator().manual_seed(2), DTYPE, DEVICE
    )
    observable = heisenberg_ring_matrix(num_qubits, 1.0, 1.0, DTYPE, DEVICE)
    reference_state = run_circuit(circuit, input_state, max_fused_qubits=1)
    reference_energy, reference_gradient = expectation_and_gradient(
        circuit, input_state, observable, max_fused_qubits=1
    )
    for max_fused_qubits in (2, 3, 5):
        fused_state = run_circuit(circuit, input_state, max_fused_qubits)
        energy, gradient = expectation_and_gradient(
            circuit, input_state, observable, max_fused_qubits
        )
        assert torch.allclose(fused_state, reference_state, atol=1e-12)
        assert torch.allclose(energy, reference_energy, atol=1e-11)
        assert torch.allclose(gradient, reference_gradient, atol=1e-11)


def test_several_inputs_per_trial_match_one_input_at_a_time():
    num_qubits, num_trials, num_inputs = 4, 3, 6
    circuit = _circuit(
        "mirrored", "random", num_trials=num_trials, num_qubits=num_qubits
    )
    generator = torch.Generator().manual_seed(4)
    inputs = torch.randn((2**num_qubits, num_inputs), generator=generator, dtype=DTYPE)
    inputs = (inputs / inputs.norm(dim=0)).to(torch.complex128)
    batched = run_circuit(circuit, inputs[None].expand(num_trials, -1, -1))
    for input_index in range(num_inputs):
        single = run_circuit(
            circuit,
            inputs[None, :, input_index : input_index + 1].expand(num_trials, -1, -1),
        )
        assert torch.allclose(
            batched[:, :, input_index : input_index + 1], single, atol=1e-12
        )
    assert torch.allclose(
        batched.norm(dim=1), torch.ones((num_trials, num_inputs), dtype=DTYPE)
    )


def test_sqrt_hadamard_state_has_the_expected_bloch_vector():
    state = sqrt_hadamard_state(1, 1, DTYPE, DEVICE)[0, :, 0]
    paulis = pauli_matrices(torch.complex128, DEVICE)
    bloch_vector = [float((state.conj() @ pauli @ state).real) for pauli in paulis]
    assert bloch_vector == pytest.approx([0.5, -1 / math.sqrt(2), 0.5])
    assert float(state.norm()) == pytest.approx(1.0)


def test_first_gate_gradient_with_paper_conventions_gives_fig1a_level():
    """sqrt(H) input and exp(-i theta V / 2): the gradient is -1/(2 sqrt(2)) for
    V = X, -1/4 for V = Y and 0 for V = Z, whose variance over the three axes
    is 0.0220 (the paper's Fig. 1(a) identity-block level is 0.022)."""
    num_qubits, num_trials = 4, 60
    circuit = _circuit(
        "mirrored",
        "identity_block",
        num_trials=num_trials,
        num_qubits=num_qubits,
        num_blocks=1,
        block_depth=4,
        angle_scale=0.5,
        seed=5,
    )
    input_state = sqrt_hadamard_state(num_trials, num_qubits, DTYPE, DEVICE)
    observable = zz_diagonal(num_qubits, (0, 1), DTYPE, DEVICE)
    _, gradient = expectation_and_gradient(circuit, input_state, observable)
    axes = circuit.axes[:, 0, 0]
    expected = torch.zeros(num_trials, dtype=DTYPE)
    expected[axes == AXIS_X] = -1 / (2 * math.sqrt(2))
    expected[axes == AXIS_Y] = -0.25
    assert torch.allclose(gradient[:, 0, 0], expected, atol=1e-10)
    assert torch.allclose(gradient[:, -1, 0], expected, atol=1e-10)
    values = torch.tensor([-1 / (2 * math.sqrt(2)), -0.25, 0.0], dtype=DTYPE)
    assert float(values.var(unbiased=False)) == pytest.approx(0.02201, abs=1e-4)
