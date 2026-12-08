from __future__ import annotations

import json
import math

import numpy as np
import pytest
import torch
from common import load_runtime_ready_config
from lib.circuits import (
    build_circuit,
    expectation_and_gradient,
    run_circuit,
    sample_rotation_axes,
    sample_uniform_angles,
    sqrt_hadamard_state,
)
from lib.dual_rail import (
    HERALDED_CZ_SUCCESS_PROBABILITY,
    DualRailSimulator,
    compile_dual_rail_circuit,
    resource_count,
    sqrt_hadamard_matrix,
)
from lib.observables import zz_diagonal
from lib.runner import train_and_evaluate

DTYPE = torch.float64
DEVICE = torch.device("cpu")
PAULI = {
    0: np.array([[0, 1], [1, 0]], dtype=complex),
    1: np.array([[0, -1j], [1j, 0]]),
    2: np.diag([1.0 + 0j, -1.0]),
}


def _qubit_circuit(structure, init, num_qubits=2, block_depth=1, seed=0):
    generator = torch.Generator().manual_seed(seed)
    axes = sample_rotation_axes(1, 2 * block_depth, num_qubits, generator)
    angles = sample_uniform_angles(1, 2 * block_depth, num_qubits, generator, DTYPE)
    return build_circuit(
        structure=structure,
        init=init,
        num_blocks=1,
        block_depth=block_depth,
        sampled_axes=axes,
        sampled_angles=angles,
        angle_scale=0.5,
        block_order="forward_then_adjoint",
    )


def test_sqrt_hadamard_matrix_squares_to_hadamard():
    hadamard = np.array([[1, 1], [1, -1]]) / math.sqrt(2)
    root = sqrt_hadamard_matrix()
    assert np.allclose(root @ root, hadamard)
    assert np.allclose(root.conj().T @ root, np.eye(2))


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_single_rotation_matches_the_qubit_gate_up_to_a_global_phase(axis):
    """One qubit, one layer: the dual-rail unitary on the rail pair equals
    exp(-i theta V / 2) up to a global phase."""
    import perceval as pcvl

    theta = 0.83
    compiled = compile_dual_rail_circuit(
        np.array([[axis]]), np.array([False]), with_sqrt_hadamard_input=False
    )
    assert compiled.num_cz_gates == 0 and compiled.num_modes == 2
    circuit = compiled.circuit
    circuit.get_parameters()[0].set_value(theta)
    unitary = np.array(pcvl.Matrix(circuit.compute_unitary()))
    expected = math.cos(theta / 2) * np.eye(2) - 1j * math.sin(theta / 2) * PAULI[axis]
    phase = (
        unitary[0, 0] / expected[0, 0]
        if abs(expected[0, 0]) > 1e-9
        else unitary[0, 1] / expected[0, 1]
    )
    assert abs(abs(phase) - 1) < 1e-12
    assert np.allclose(unitary, phase * expected)


def test_compiled_circuit_counts_modes_photons_and_heralds():
    circuit = _qubit_circuit("mirrored", "identity_block")
    compiled = compile_dual_rail_circuit(
        circuit.axes[0].numpy(), circuit.cz_first.numpy(), with_sqrt_hadamard_input=True
    )
    # 2 qubits, 2 layers: one CZ per layer, 2 herald modes and photons per CZ.
    assert compiled.num_cz_gates == 2
    assert compiled.num_modes == 4 + 2 * 2
    assert compiled.num_photons == 2 + 2 * 2
    assert compiled.input_occupation[:4] == [1, 0, 1, 0]
    assert len(compiled.herald_modes) == 4
    assert all(compiled.input_occupation[mode] == 1 for mode in compiled.herald_modes)


@pytest.mark.parametrize(
    ("structure", "init"), [("mirrored", "identity_block"), ("plain", "random")]
)
def test_heralded_dual_rail_circuit_reproduces_the_qubit_simulator(structure, init):
    circuit = _qubit_circuit(structure, init, seed=4)
    input_state = sqrt_hadamard_state(1, 2, DTYPE, DEVICE)
    observable = zz_diagonal(2, (0, 1), DTYPE, DEVICE)
    reference_expectation, reference_gradient = expectation_and_gradient(
        circuit, input_state, observable
    )
    reference_state = run_circuit(circuit, input_state)[0, :, 0]
    reference_distribution = (
        reference_state.real.square() + reference_state.imag.square()
    )

    compiled = compile_dual_rail_circuit(
        circuit.axes[0].numpy(), circuit.cz_first.numpy(), with_sqrt_hadamard_input=True
    )
    simulator = DualRailSimulator(compiled, DTYPE, DEVICE)
    angles = circuit.angles.reshape(1, -1).clone().requires_grad_(True)
    distribution, success = simulator.heralded_distribution(angles)
    expectation = (distribution * observable).sum(dim=1)
    (gradient,) = torch.autograd.grad(expectation.sum(), angles)

    assert torch.allclose(distribution[0], reference_distribution, atol=1e-10)
    assert torch.allclose(expectation, reference_expectation, atol=1e-10)
    assert torch.allclose(gradient, reference_gradient.reshape(1, -1), atol=1e-10)
    assert float(success.detach()) == pytest.approx(
        HERALDED_CZ_SUCCESS_PROBABILITY**2, rel=1e-10
    )
    if init == "identity_block":
        prepared = (
            input_state[0, :, 0].real.square() + input_state[0, :, 0].imag.square()
        )
        assert torch.allclose(distribution[0], prepared, atol=1e-10)


def test_resource_count_for_the_paper_scale_circuit():
    resources = resource_count(12, 120)
    assert resources["cz_gates"] == 120 * 11
    assert resources["modes"] == 24 + 2 * 1320
    assert resources["photons"] == 12 + 2 * 1320
    assert resources["log10_all_heralds_succeed"] == pytest.approx(
        1320 * math.log10(2 / 27)
    )


def test_reduced_dual_rail_check_run(tmp_path):
    cfg = load_runtime_ready_config("dual_rail_check_reduced")
    run_dir = tmp_path / "run"
    train_and_evaluate(cfg, run_dir)
    status = json.loads((run_dir / "run_status.json").read_text())
    metrics = json.loads((run_dir / "metrics.json").read_text())
    assert status["status"] == "COMPLETED"
    for case in metrics["cases"].values():
        assert case["max_abs_difference_heralded_distribution"] < 1e-9
        assert case["max_abs_difference_expectation"] < 1e-9
        assert case["max_abs_difference_gradient"] < 1e-9
        assert case["max_relative_difference_success_probability"] < 1e-9
        assert (
            case["hardware"]["photon_number"] == 6
            and case["hardware"]["number_of_modes"] == 8
        )
