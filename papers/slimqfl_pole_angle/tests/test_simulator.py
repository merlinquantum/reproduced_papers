"""Simulator checks against dense Kronecker-product matrices."""

from __future__ import annotations

import math

import common  # noqa: F401  (puts the paper folder on sys.path)
import torch
from lib.simulator import (
    apply_pqc,
    cnot_ring_permutation,
    encode_features,
    pauli_z_x_expectations,
    pole_observables,
    rx_matrix,
    ry_matrix,
    rz_matrix,
)

I2 = torch.eye(2, dtype=torch.complex128)
Z = torch.tensor([[1, 0], [0, -1]], dtype=torch.complex128)
X = torch.tensor([[0, 1], [1, 0]], dtype=torch.complex128)


def on_qubit(gate, qubit, num_qubits=4):
    out = torch.ones(1, 1, dtype=torch.complex128)
    for index in range(num_qubits):
        out = torch.kron(out, gate if index == qubit else I2)
    return out


def dense_cnot(control, target, num_qubits=4):
    dim = 2**num_qubits
    matrix = torch.zeros(dim, dim, dtype=torch.complex128)
    for index in range(dim):
        bits = [(index >> (num_qubits - 1 - q)) & 1 for q in range(num_qubits)]
        if bits[control]:
            bits[target] ^= 1
        new = sum(bit << (num_qubits - 1 - q) for q, bit in enumerate(bits))
        matrix[new, index] = 1
    return matrix


def dense_state(features, angles):
    state = torch.zeros(16, dtype=torch.complex128)
    state[0] = 1
    for qubit in range(4):
        pixels = features[4 * qubit : 4 * qubit + 4] * math.pi
        for gate in (
            ry_matrix(pixels[0]),
            rz_matrix(pixels[1]),
            rx_matrix(pixels[2]),
            ry_matrix(pixels[3]),
        ):
            state = on_qubit(gate.to(torch.complex128), qubit) @ state
    for layer in range(angles.shape[0]):
        for qubit in range(4):
            for axis, builder in enumerate((rx_matrix, ry_matrix, rz_matrix)):
                state = (
                    on_qubit(
                        builder(angles[layer, qubit, axis]).to(torch.complex128), qubit
                    )
                    @ state
                )
        for control in range(4):
            state = dense_cnot(control, (control + 1) % 4) @ state
    return state


def test_batched_simulator_matches_dense_reference():
    generator = torch.Generator().manual_seed(3)
    features = torch.rand(2, 3, 16, generator=generator, dtype=torch.float64)
    angles = (
        torch.rand(2, 3, 4, 3, generator=generator, dtype=torch.float64) * 2 - 1
    ) * math.pi
    state = encode_features(features, 4, torch.complex128, "row")
    state = apply_pqc(state, angles, cnot_ring_permutation(4))
    z_values, x_values = pauli_z_x_expectations(state, 4)
    for device in range(2):
        for sample in range(3):
            reference = dense_state(features[device, sample], angles[device])
            assert torch.allclose(state[device, sample], reference, atol=1e-10)
            for qubit in range(4):
                z_ref = (reference.conj() @ on_qubit(Z, qubit) @ reference).real
                x_ref = (reference.conj() @ on_qubit(X, qubit) @ reference).real
                assert abs(z_values[device, sample, qubit] - z_ref) < 1e-10
                assert abs(x_values[device, sample, qubit] - x_ref) < 1e-10


# torchquantum/encoding/encodings.py, "4x4_ryzxy" (read 2026-12-08): pixel
# index i drives gate ("ry", "rz", "rx", "ry")[i // 4] on wire i % 4, in list order.
TORCHQUANTUM_4X4_RYZXY = [
    (("ry", "rz", "rx", "ry")[i // 4], i, i % 4) for i in range(16)
]


def test_column_layout_matches_torchquantum_4x4_ryzxy():
    builders = {"rx": rx_matrix, "ry": ry_matrix, "rz": rz_matrix}
    generator = torch.Generator().manual_seed(5)
    features = torch.rand(1, 3, 16, generator=generator, dtype=torch.float64)
    encoded = encode_features(features, 4, torch.complex128, "column")
    for sample in range(3):
        reference = torch.zeros(16, dtype=torch.complex128)
        reference[0] = 1
        for func, pixel, wire in TORCHQUANTUM_4X4_RYZXY:
            gate = builders[func](math.pi * features[0, sample, pixel])
            reference = on_qubit(gate.to(torch.complex128), wire) @ reference
        assert torch.allclose(encoded[0, sample], reference, atol=1e-12)
    row = encode_features(features, 4, torch.complex128, "row")
    assert not torch.allclose(row, encoded)


def test_pole_readout_is_eq14_observable():
    z_values = torch.tensor([[[0.3, -0.2]]], dtype=torch.float64)
    x_values = torch.tensor([[[0.5, 0.1]]], dtype=torch.float64)
    at_zero = pole_observables(
        z_values, x_values, torch.zeros(1, 2, dtype=torch.float64)
    )
    assert torch.allclose(at_zero, z_values)
    at_half_pi = pole_observables(
        z_values, x_values, torch.full((1, 2), math.pi / 2, dtype=torch.float64)
    )
    assert torch.allclose(at_half_pi, -x_values)
    # Eq. 14: R(theta/2)^T Z R(theta/2) = cos(theta) Z - sin(theta) X.
    theta = 0.7
    rotation = torch.tensor(
        [
            [math.cos(theta / 2), -math.sin(theta / 2)],
            [math.sin(theta / 2), math.cos(theta / 2)],
        ],
        dtype=torch.complex128,
    )
    measurement = rotation.T @ Z @ rotation
    assert torch.allclose(measurement, math.cos(theta) * Z - math.sin(theta) * X)
