"""Batched simulator against a dense-matrix reference."""

from __future__ import annotations

from functools import reduce

import numpy as np
import pytest
import torch
from lib.circuits import build_circuit
from lib.statevector import simulate

_I = np.eye(2)
_P0 = np.diag([1.0, 0.0])
_P1 = np.diag([0.0, 1.0])


def _rotation(axis: str, angle: float) -> np.ndarray:
    pauli = {
        "x": np.array([[0, 1], [1, 0]], dtype=complex),
        "y": np.array([[0, -1j], [1j, 0]], dtype=complex),
        "z": np.array([[1, 0], [0, -1]], dtype=complex),
    }[axis]
    return np.cos(angle / 2) * np.eye(2) - 1j * np.sin(angle / 2) * pauli


def _embed(operators: dict[int, np.ndarray], n: int) -> np.ndarray:
    # Qubit 0 is the most significant tensor factor, as in the simulator.
    return reduce(np.kron, [operators.get(q, _I) for q in range(n)])


def _dense_state(circuit, parameters: np.ndarray) -> np.ndarray:
    n = circuit.n_qubits
    state = np.zeros(2**n, dtype=complex)
    state[0] = 1.0
    hadamard = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
    for gate in circuit.gates:
        if gate.name == "i":
            continue
        if gate.name == "h":
            unitary = _embed({gate.wires[0]: hadamard}, n)
        elif gate.name in {"rx", "ry", "rz"}:
            unitary = _embed(
                {
                    gate.wires[0]: _rotation(
                        gate.name[1], parameters[gate.parameter_index]
                    )
                },
                n,
            )
        else:
            control, target = gate.wires
            single = {
                "cnot": np.array([[0, 1], [1, 0]]),
                "cz": np.diag([1, -1]),
            }.get(gate.name)
            if single is None:
                single = _rotation(gate.name[2], parameters[gate.parameter_index])
            unitary = _embed({control: _P0}, n) + _embed(
                {control: _P1, target: single}, n
            )
        state = unitary @ state
    return state


@pytest.mark.parametrize(
    "circuit_id", ["2", "5", "9", "10", "11", "12", "14", "15", "19"]
)
def test_simulator_matches_dense_reference(circuit_id):
    circuit = build_circuit(circuit_id, 4, 2)
    generator = torch.Generator().manual_seed(11)
    parameters = (
        2
        * torch.pi
        * torch.rand(
            (3, circuit.n_parameters), generator=generator, dtype=torch.float64
        )
    )
    states = simulate(circuit, parameters).numpy()
    for row in range(3):
        expected = _dense_state(circuit, parameters[row].numpy())
        np.testing.assert_allclose(states[row], expected, atol=1e-12)


def test_simulation_preserves_norm_at_eight_qubits():
    circuit = build_circuit("6", 8, 1)
    generator = torch.Generator().manual_seed(5)
    parameters = (
        2
        * torch.pi
        * torch.rand(
            (16, circuit.n_parameters), generator=generator, dtype=torch.float64
        )
    )
    norms = torch.linalg.vector_norm(simulate(circuit, parameters), dim=1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-12)


def test_wrong_parameter_shape_fails():
    circuit = build_circuit("1", 4, 1)
    with pytest.raises(ValueError, match="Expected parameters"):
        simulate(circuit, torch.zeros((2, 3), dtype=torch.float64))
