"""Batched pure-state simulation of the circuit templates in ``lib.circuits``.

State tensors have shape ``(batch, 2, 2, ..., 2)`` with one axis per qubit;
axis ``1 + q`` is qubit ``q`` (qubit 0 is the top wire in the paper's
diagrams). Each batch element carries its own parameter vector, so one call
simulates every sampled state of a circuit instance at once.
"""

from __future__ import annotations

import math

import torch

from .circuits import Circuit

_INV_SQRT2 = 1.0 / math.sqrt(2.0)


def _rotation_matrices(name: str, angles: torch.Tensor) -> torch.Tensor:
    """Return per-sample 2x2 rotation matrices ``exp(-i angle P / 2)``.

    Parameters
    ----------
    name : str
        ``"x"``, ``"y"`` or ``"z"``.
    angles : torch.Tensor
        Real tensor of shape ``(batch,)``.

    Returns
    -------
    torch.Tensor
        Complex tensor of shape ``(batch, 2, 2)``.
    """
    half = angles / 2
    cos = torch.cos(half).to(_complex_dtype(angles.dtype))
    sin = torch.sin(half).to(_complex_dtype(angles.dtype))
    zero = torch.zeros_like(cos)
    if name == "x":
        rows = [[cos, -1j * sin], [-1j * sin, cos]]
    elif name == "y":
        rows = [[cos, -sin], [sin, cos]]
    elif name == "z":
        phase = torch.exp(-1j * half.to(cos.dtype))
        rows = [[phase, zero], [zero, phase.conj()]]
    else:
        raise ValueError(f"Unknown rotation axis '{name}'")
    return torch.stack([torch.stack(row, dim=-1) for row in rows], dim=-2)


def _complex_dtype(real_dtype: torch.dtype) -> torch.dtype:
    if real_dtype == torch.float64:
        return torch.complex128
    if real_dtype == torch.float32:
        return torch.complex64
    raise ValueError(f"Unsupported real dtype for simulation: {real_dtype}")


def _apply_single_qubit(
    state: torch.Tensor, matrices: torch.Tensor, qubit: int
) -> torch.Tensor:
    """Apply per-sample (``(batch, 2, 2)``) or shared (``(2, 2)``) matrices."""
    moved = state.movedim(qubit + 1, -1)
    if matrices.dim() == 2:
        updated = moved @ matrices.transpose(0, 1)
    else:
        shape = (moved.shape[0],) + (1,) * (moved.dim() - 2) + (2, 2)
        updated = (matrices.reshape(shape) @ moved.unsqueeze(-1)).squeeze(-1)
    return updated.movedim(-1, qubit + 1)


def _apply_controlled(
    state: torch.Tensor, matrices: torch.Tensor, control: int, target: int
) -> torch.Tensor:
    """Apply a controlled single-qubit gate on the ``control = 1`` subspace."""
    controlled = state.select(control + 1, 1)
    target_axis = target + 1 if target < control else target
    updated = _apply_single_qubit(controlled, matrices, target_axis - 1)
    state = state.clone()
    state.select(control + 1, 1).copy_(updated)
    return state


def simulate(circuit: Circuit, parameters: torch.Tensor) -> torch.Tensor:
    """Simulate ``U(theta)|0...0>`` for a batch of parameter vectors.

    Parameters
    ----------
    circuit : Circuit
        Unrolled circuit instance.
    parameters : torch.Tensor
        Real tensor of shape ``(batch, circuit.n_parameters)``.

    Returns
    -------
    torch.Tensor
        Complex state vectors of shape ``(batch, 2 ** n_qubits)``.

    Raises
    ------
    ValueError
        If the parameter tensor does not match the circuit.
    """
    if parameters.dim() != 2 or parameters.shape[1] != circuit.n_parameters:
        raise ValueError(
            f"Expected parameters of shape (batch, {circuit.n_parameters}), "
            f"got {tuple(parameters.shape)}"
        )
    batch = parameters.shape[0]
    complex_dtype = _complex_dtype(parameters.dtype)
    n = circuit.n_qubits
    state = torch.zeros(
        (batch,) + (2,) * n, dtype=complex_dtype, device=parameters.device
    )
    state.view(batch, -1)[:, 0] = 1.0

    hadamard = torch.tensor(
        [[_INV_SQRT2, _INV_SQRT2], [_INV_SQRT2, -_INV_SQRT2]],
        dtype=complex_dtype,
        device=parameters.device,
    )
    pauli_x = torch.tensor(
        [[0, 1], [1, 0]], dtype=complex_dtype, device=parameters.device
    )
    pauli_z = torch.tensor(
        [[1, 0], [0, -1]], dtype=complex_dtype, device=parameters.device
    )

    for gate in circuit.gates:
        if gate.name == "i":
            continue
        if gate.name == "h":
            state = _apply_single_qubit(state, hadamard, gate.wires[0])
        elif gate.name in {"rx", "ry", "rz"}:
            matrices = _rotation_matrices(
                gate.name[1], parameters[:, gate.parameter_index]
            )
            state = _apply_single_qubit(state, matrices, gate.wires[0])
        elif gate.name == "cnot":
            state = _apply_controlled(state, pauli_x, *gate.wires)
        elif gate.name == "cz":
            state = _apply_controlled(state, pauli_z, *gate.wires)
        elif gate.name in {"crx", "crz"}:
            matrices = _rotation_matrices(
                gate.name[2], parameters[:, gate.parameter_index]
            )
            state = _apply_controlled(state, matrices, *gate.wires)
        else:
            raise ValueError(f"Simulator does not support gate '{gate.name}'")
    return state.reshape(batch, -1)


def haar_random_states(
    n_qubits: int,
    n_states: int,
    generator: torch.Generator,
    real_dtype: torch.dtype,
    device: torch.device | str,
) -> torch.Tensor:
    """Sample Haar-random pure states as normalised complex Gaussian vectors.

    Parameters
    ----------
    n_qubits : int
        Number of qubits.
    n_states : int
        Number of states to draw.
    generator : torch.Generator
        Seeded generator on ``device``.
    real_dtype : torch.dtype
        ``torch.float64`` or ``torch.float32``.
    device : torch.device | str
        Device for the returned tensor.

    Returns
    -------
    torch.Tensor
        Complex tensor of shape ``(n_states, 2 ** n_qubits)``.
    """
    dimension = 2**n_qubits
    real = torch.randn(
        (n_states, dimension, 2), generator=generator, dtype=real_dtype, device=device
    )
    states = torch.complex(real[..., 0], real[..., 1])
    return states / torch.linalg.vector_norm(states, dim=1, keepdim=True)
