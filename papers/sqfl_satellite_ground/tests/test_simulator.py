"""Check the statevector simulator against dense-matrix references."""

from __future__ import annotations

import math
from functools import reduce

import torch
from common import PROJECT_DIR  # noqa: F401  (puts the repo root and paper on sys.path)
from lib.simulator import (
    apply_cnot,
    apply_pqc,
    encode_features,
    pauli_expectations,
    pole_axis,
    rx_matrix,
    ry_matrix,
)

DTYPE = torch.complex128
I2 = torch.eye(2, dtype=DTYPE)
X = torch.tensor([[0, 1], [1, 0]], dtype=DTYPE)
Y = torch.tensor([[0, -1j], [1j, 0]], dtype=DTYPE)
Z = torch.tensor([[1, 0], [0, -1]], dtype=DTYPE)


def kron_all(matrices):
    return reduce(torch.kron, matrices)


def single(gate, qubit, num_qubits):
    return kron_all([gate if q == qubit else I2 for q in range(num_qubits)])


def dense_cnot(control, target, num_qubits):
    size = 2**num_qubits
    matrix = torch.zeros(size, size, dtype=DTYPE)
    for index in range(size):
        bits = [(index >> (num_qubits - 1 - q)) & 1 for q in range(num_qubits)]
        if bits[control]:
            bits[target] ^= 1
        out = sum(bit << (num_qubits - 1 - q) for q, bit in enumerate(bits))
        matrix[out, index] = 1
    return matrix


def reference_state(features, angles, num_qubits):
    per_qubit = features.shape[0] // num_qubits
    state = torch.zeros(2**num_qubits, dtype=DTYPE)
    state[0] = 1
    for qubit in range(num_qubits):
        for k in range(per_qubit):
            value = torch.tensor(
                math.pi * float(features[qubit * per_qubit + k]), dtype=torch.float64
            )
            gate = rx_matrix(value, DTYPE) if k % 2 == 0 else ry_matrix(value, DTYPE)
            state = single(gate, qubit, num_qubits) @ state
    for layer in range(angles.shape[0]):
        for qubit in range(num_qubits):
            gate = ry_matrix(angles[layer, qubit, 1], DTYPE) @ rx_matrix(
                angles[layer, qubit, 0], DTYPE
            )
            state = single(gate, qubit, num_qubits) @ state
        for control in range(num_qubits):
            state = dense_cnot(control, (control + 1) % num_qubits, num_qubits) @ state
    return state


def test_rotation_matrices_match_definitions():
    angle = torch.tensor(0.7, dtype=torch.float64)
    expected_rx = torch.linalg.matrix_exp(-0.5j * 0.7 * X)
    expected_ry = torch.linalg.matrix_exp(-0.5j * 0.7 * Y)
    assert torch.allclose(rx_matrix(angle, DTYPE), expected_rx)
    assert torch.allclose(ry_matrix(angle, DTYPE), expected_ry)


def test_cnot_matches_dense_matrix():
    generator = torch.Generator().manual_seed(1)
    vector = torch.randn(16, dtype=torch.float64, generator=generator) + 0j
    state = vector.to(DTYPE).reshape(1, 2, 2, 2, 2)
    for control, target in ((0, 1), (3, 0), (2, 1)):
        out = apply_cnot(state, control, target).reshape(-1)
        assert torch.allclose(out, dense_cnot(control, target, 4) @ vector.to(DTYPE))


def test_encoder_and_pqc_match_dense_simulation():
    generator = torch.Generator().manual_seed(0)
    for num_features in (8, 16):
        features = torch.rand(3, num_features, dtype=torch.float64, generator=generator)
        angles = (
            torch.rand(10, 4, 2, dtype=torch.float64, generator=generator) * 2 * math.pi
        )
        state = apply_pqc(encode_features(features, 4, DTYPE, "row"), angles)
        for b in range(3):
            expected = reference_state(features[b], angles, 4)
            assert torch.allclose(state[b].reshape(-1), expected, atol=1e-12)


def test_pauli_expectations_match_dense_operators():
    generator = torch.Generator().manual_seed(2)
    raw = torch.randn(
        2, 16, dtype=torch.float64, generator=generator
    ) + 1j * torch.randn(2, 16, dtype=torch.float64, generator=generator)
    raw = raw / raw.norm(dim=1, keepdim=True)
    expectations = pauli_expectations(raw.reshape(2, 2, 2, 2, 2))
    for b in range(2):
        for qubit in range(4):
            for axis, pauli in enumerate((X, Y, Z)):
                operator = single(pauli, qubit, 4)
                expected = (raw[b].conj() @ operator @ raw[b]).real
                assert math.isclose(
                    float(expectations[b, qubit, axis]), float(expected), abs_tol=1e-12
                )


def test_pole_axis_is_unit_and_z_at_origin():
    assert torch.allclose(
        pole_axis(torch.zeros(2, dtype=torch.float64)),
        torch.tensor([0.0, 0.0, 1.0], dtype=torch.float64),
    )
    axis = pole_axis(torch.tensor([1.1, -0.4], dtype=torch.float64))
    assert math.isclose(float(axis.norm()), 1.0, abs_tol=1e-12)


def test_column_layout_reads_image_columns():
    """Column layout gives qubit q the pixels q, q + 4, q + 8, q + 12 (torchquantum stride)."""
    generator = torch.Generator().manual_seed(1)
    image = torch.rand(2, 4, 4, dtype=torch.float64, generator=generator)
    row_major = image.reshape(2, 16)
    transposed = image.transpose(1, 2).reshape(2, 16)
    column_state = encode_features(row_major, 4, DTYPE, "column")
    row_state_of_transpose = encode_features(transposed, 4, DTYPE, "row")
    assert torch.allclose(column_state, row_state_of_transpose, atol=1e-12)
    assert not torch.allclose(
        column_state, encode_features(row_major, 4, DTYPE, "row"), atol=1e-6
    )
    # Qubit 0 alone: RY(pi p12) RX(pi p8) RY(pi p4) RX(pi p0) |0>.
    pixels = row_major[0, [0, 4, 8, 12]]
    single = torch.tensor([[1.0], [0.0]], dtype=DTYPE)
    for k, pixel in enumerate(pixels):
        gate = rx_matrix if k % 2 == 0 else ry_matrix
        single = gate(math.pi * pixel.reshape(1), DTYPE)[0] @ single
    reduced = column_state[0].reshape(2, 8)
    norms = reduced.abs().pow(2).sum(dim=1)
    assert torch.allclose(norms, single[:, 0].abs().pow(2), atol=1e-12)


def test_unknown_encoder_layout_is_rejected():
    features = torch.zeros(1, 16, dtype=torch.float64)
    try:
        encode_features(features, 4, DTYPE, "diagonal")
    except ValueError as error:
        assert "diagonal" in str(error)
    else:
        raise AssertionError("unknown layout accepted")
