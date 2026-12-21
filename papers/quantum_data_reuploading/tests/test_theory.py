"""Checks of the Eq. (26) and Eq. (27) constructions."""

from __future__ import annotations

import pytest
import torch
from common import PROJECT_DIR  # noqa: F401  (puts the project on sys.path)
from lib.theory import (
    ClassicalRotation,
    constructive_polynomial_outputs,
    generalized_pauli,
    polynomial_values,
    rz_unitary,
    weak_upload_bound,
    weak_upload_error_curve,
)

DTYPE = torch.float64


def test_rz_rotates_the_bloch_vector_about_z_by_the_angle():
    from lib.quantum import bloch_vector, density_from_bloch

    start = density_from_bloch(torch.tensor([[1.0, 0.0, 0.0]], dtype=DTYPE))
    unitary = rz_unitary(0.7, DTYPE)
    rotated = bloch_vector(unitary @ start @ unitary.conj().T)
    angle = torch.tensor(0.7, dtype=DTYPE)
    expected = torch.stack(
        [torch.cos(angle), torch.sin(angle), torch.tensor(0.0, dtype=DTYPE)]
    )[None]
    assert torch.allclose(rotated, expected, atol=1e-12)


@pytest.mark.parametrize(
    ("coefficients", "deltas"),
    [
        ([0.0, 1.0], [1.0, 0.5, 0.1, 0.01]),
        ([0.3, 0.6, -1.65, -0.6, 3.0], [1 / 3, 1 / 5, 1 / 10, 1 / 100]),
    ],
)
def test_eq27_circuit_converges_to_the_polynomial(coefficients, deltas):
    lambdas = torch.linspace(-1.0, 1.0, 101, dtype=DTYPE)
    target = polynomial_values(coefficients, lambdas)
    errors = [
        (constructive_polynomial_outputs(coefficients, delta, lambdas) - target)
        .abs()
        .max()
        .item()
        for delta in deltas
    ]
    assert errors == sorted(errors, reverse=True), errors
    assert errors[-1] < 0.05 * max(1.0, target.abs().max().item())


def test_eq27_output_is_exactly_the_polynomial_at_every_order_in_delta_for_L1():
    """For L = 1 the output is sin(v_2 Delta) / Delta * lambda + v_1 (Eq. 7)."""
    lambdas = torch.linspace(-1.0, 1.0, 11, dtype=DTYPE)
    delta = 0.8
    outputs = constructive_polynomial_outputs([0.2, 1.0], delta, lambdas)
    expected = torch.sin(torch.tensor(delta)) / delta * lambdas + 0.2
    assert torch.allclose(outputs, expected, atol=1e-12)


def test_generalized_paulis_are_hermitian_traceless_involutions():
    for qubits in (1, 2):
        for index in range(1, 4**qubits):
            matrix = generalized_pauli(index, qubits, DTYPE)
            assert torch.allclose(matrix, matrix.conj().T)
            assert torch.allclose(
                matrix @ matrix, torch.eye(2**qubits, dtype=matrix.dtype)
            )
            assert abs(torch.trace(matrix)) < 1e-12
    with pytest.raises(ValueError):
        generalized_pauli(0, 1, DTYPE)


def test_weak_upload_bound_formula():
    rotations = [ClassicalRotation(1.0, 1, 1), ClassicalRotation(-2.0, 2, 3)]
    assert weak_upload_bound(rotations, [2, 4]) == pytest.approx(6 * (1 / 2 + 4 / 4))


@pytest.mark.parametrize("qubits", [1, 2])
def test_eq26_error_is_below_the_bound_and_shrinks_with_uploads(qubits):
    curve = weak_upload_error_curve(
        qubits=qubits,
        rotation_angles=[0.7, -1.3, 2.0],
        multipliers=[1, 4, 16],
        state_count=30,
        seed=3,
    )
    assert all(entry["ratio"] <= 1.0 for entry in curve), curve
    errors = [entry["max_trace_norm_error"] for entry in curve]
    assert errors[0] > errors[1] > errors[2]
