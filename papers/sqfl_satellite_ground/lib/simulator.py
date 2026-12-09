"""Batched statevector simulator for the sQNN of Figs. 1-2.

State layout: a complex tensor of shape ``(B, 2, ..., 2)`` with one axis per
qubit; axis ``q + 1`` is qubit ``q`` (qubit 0 is the most significant bit of
the flattened index). Everything is differentiable, so gradients come from
autograd. Gate helpers are adapted from
``papers/qfl_entangled_superposition/lib/simulator.py`` and generalised to
``Q`` qubits.
"""

from __future__ import annotations

import math

import torch


def complex_dtype_for(real_dtype: torch.dtype) -> torch.dtype:
    """Return the complex dtype matching a real floating dtype."""
    if real_dtype == torch.float64:
        return torch.complex128
    if real_dtype == torch.float32:
        return torch.complex64
    raise ValueError(
        f"Unsupported simulation dtype {real_dtype}; use float32 or float64"
    )


def rx_matrix(angle: torch.Tensor, complex_dtype: torch.dtype) -> torch.Tensor:
    """Return ``RX(angle) = exp(-i angle X / 2)``, shape ``angle.shape + (2, 2)``."""
    cos, sin = torch.cos(angle / 2), torch.sin(angle / 2)
    zero = torch.zeros_like(cos)
    real = torch.stack([torch.stack([cos, zero], -1), torch.stack([zero, cos], -1)], -2)
    imag = torch.stack(
        [torch.stack([zero, -sin], -1), torch.stack([-sin, zero], -1)], -2
    )
    return torch.complex(real, imag).to(complex_dtype)


def ry_matrix(angle: torch.Tensor, complex_dtype: torch.dtype) -> torch.Tensor:
    """Return ``RY(angle) = exp(-i angle Y / 2)``, shape ``angle.shape + (2, 2)``."""
    cos, sin = torch.cos(angle / 2), torch.sin(angle / 2)
    matrix = torch.stack(
        [torch.stack([cos, -sin], -1), torch.stack([sin, cos], -1)], -2
    )
    return matrix.to(complex_dtype)


def apply_single_qubit(
    state: torch.Tensor, gate: torch.Tensor, qubit: int
) -> torch.Tensor:
    """Apply a 2x2 ``gate`` (shared, or one per batch element) to ``qubit``.

    Parameters
    ----------
    state : torch.Tensor
        State of shape ``(B, 2, ..., 2)``.
    gate : torch.Tensor
        Shape ``(2, 2)`` for a gate shared by the batch, or ``(B, 2, 2)``.
    qubit : int
        Target qubit.

    Returns
    -------
    torch.Tensor
        New state with the same shape.
    """
    moved = torch.movedim(state, qubit + 1, -1)
    if gate.dim() == 3:
        # Broadcast the per-sample gate over the remaining qubit axes.
        view = (gate.shape[0],) + (1,) * (moved.dim() - 2) + (2, 2)
        out = (moved.unsqueeze(-2) @ gate.transpose(-1, -2).reshape(view)).squeeze(-2)
    else:
        out = moved @ gate.transpose(-1, -2)
    return torch.movedim(out, -1, qubit + 1)


def apply_cnot(state: torch.Tensor, control: int, target: int) -> torch.Tensor:
    """Apply CNOT: flip ``target`` on the ``control = |1>`` half of the state."""
    control_axis, target_axis = control + 1, target + 1
    zero_half = state.narrow(control_axis, 0, 1)
    one_half = state.narrow(control_axis, 1, 1).flip(target_axis)
    return torch.cat([zero_half, one_half], dim=control_axis)


ENCODER_LAYOUTS = ("row", "column")


def encode_features(
    features: torch.Tensor,
    num_qubits: int,
    complex_dtype: torch.dtype,
    layout: str,
) -> torch.Tensor:
    """Angle-encode features into a product state ``U_enc(X)|0...0>`` (Eq. 6).

    Fig. 1 shows RX then RY on every qubit. Feature ``k`` of qubit ``q`` is
    ``features[:, q * m + k]`` with ``m = num_features / num_qubits`` features
    per qubit, applied as RX(pi x_0), RY(pi x_1), RX(pi x_2), RY(pi x_3), ...
    With 8 features (m = 2) this is exactly Fig. 1; with 16 features (m = 4) the
    Fig. 1 block is applied twice, so qubit ``q`` reads image row ``q``. The
    pi scaling is our choice (pixels lie in [0, 1]).

    ``layout="column"`` uses torchquantum's pixel assignment (its
    ``4x4_ryzxy`` encoder gives wire ``q`` the pixels ``q, q + Q, q + 2Q, ...``,
    i.e. image column ``q`` on a 4x4 image, gate ``r`` for image row ``r``).
    It applies the same RX/RY gate sequence to the strided features. Every
    result before 2026-12-09 uses ``"row"`` (LOG.md, "Encoder layout check").

    Parameters
    ----------
    features : torch.Tensor
        Real tensor of shape ``(B, num_features)``.
    num_qubits : int
        Number of qubits ``Q``; must divide ``num_features``.
    complex_dtype : torch.dtype
        Complex dtype of the returned state.
    layout : str
        ``"row"`` (qubit ``q`` gets features ``q m .. q m + m - 1``) or
        ``"column"`` (qubit ``q`` gets features ``q, q + Q, q + 2Q, ...``).

    Returns
    -------
    torch.Tensor
        State of shape ``(B,) + (2,) * Q``.

    Raises
    ------
    ValueError
        If the features cannot be split over the qubits or the layout is unknown.
    """
    batch, num_features = features.shape
    if num_features % num_qubits:
        raise ValueError(
            f"{num_features} features cannot be split over {num_qubits} qubits"
        )
    if layout not in ENCODER_LAYOUTS:
        raise ValueError(
            f"Unknown encoder layout {layout!r}; expected {ENCODER_LAYOUTS}"
        )
    per_qubit = num_features // num_qubits
    if layout == "column":
        features = features.reshape(batch, per_qubit, num_qubits).transpose(1, 2)
    angles = math.pi * features.reshape(batch, num_qubits, per_qubit)
    qubit_states = []
    for qubit in range(num_qubits):
        column = torch.zeros(batch, 2, 1, dtype=complex_dtype, device=features.device)
        column[:, 0, 0] = 1
        for k in range(per_qubit):
            matrix = rx_matrix if k % 2 == 0 else ry_matrix
            column = matrix(angles[:, qubit, k], complex_dtype) @ column
        qubit_states.append(column[:, :, 0])
    # Kronecker product over qubits; qubit 0 ends up as the most significant bit.
    state = qubit_states[0]
    for single in qubit_states[1:]:
        state = torch.einsum("bi,bj->bij", state, single).reshape(batch, -1)
    return state.reshape(batch, *([2] * num_qubits))


def apply_pqc(state: torch.Tensor, angles: torch.Tensor) -> torch.Tensor:
    """Apply the PQC ``U(phi)`` of Fig. 1 (Eq. 9).

    Each layer applies RX(phi[l, q, 0]) then RY(phi[l, q, 1]) on every qubit,
    followed by the CNOT ring 0->1, 1->2, ..., (Q-1)->0 read from Fig. 1.
    With Q = 4 and 10 layers this has the paper's 80 angle parameters.

    Parameters
    ----------
    state : torch.Tensor
        State of shape ``(B,) + (2,) * Q``.
    angles : torch.Tensor
        Real tensor of shape ``(L, Q, 2)``.

    Returns
    -------
    torch.Tensor
        Output state, same shape as ``state``.
    """
    num_layers, num_qubits, _ = angles.shape
    complex_dtype = state.dtype
    for layer in range(num_layers):
        for qubit in range(num_qubits):
            gate = ry_matrix(angles[layer, qubit, 1], complex_dtype) @ rx_matrix(
                angles[layer, qubit, 0], complex_dtype
            )
            state = apply_single_qubit(state, gate, qubit)
        for control in range(num_qubits):
            state = apply_cnot(state, control, (control + 1) % num_qubits)
    return state


def pauli_expectations(state: torch.Tensor) -> torch.Tensor:
    """Return ``(<X_q>, <Y_q>, <Z_q>)`` for every qubit.

    From the one-qubit reduced density matrix ``rho_q``:
    ``<X> = 2 Re rho_01``, ``<Y> = -2 Im rho_01``, ``<Z> = rho_00 - rho_11``,
    with ``rho_01 = sum_rest psi[..0..] conj(psi[..1..])``.

    Parameters
    ----------
    state : torch.Tensor
        State of shape ``(B,) + (2,) * Q``.

    Returns
    -------
    torch.Tensor
        Real tensor of shape ``(B, Q, 3)``.
    """
    batch = state.shape[0]
    num_qubits = state.dim() - 1
    expectations = []
    for qubit in range(num_qubits):
        moved = torch.movedim(state, qubit + 1, 1).reshape(batch, 2, -1)
        amp0, amp1 = moved[:, 0], moved[:, 1]
        rho_01 = (amp0 * amp1.conj()).sum(dim=1)
        p0 = (amp0.abs() ** 2).sum(dim=1)
        p1 = (amp1.abs() ** 2).sum(dim=1)
        expectations.append(
            torch.stack([2 * rho_01.real, -2 * rho_01.imag, p0 - p1], dim=1)
        )
    return torch.stack(expectations, dim=1)


def pole_axis(pole: torch.Tensor) -> torch.Tensor:
    """Return the unit measurement axis ``n`` of the pole ``(polar, azimuth)``.

    ``n = (sin t1 cos t2, sin t1 sin t2, cos t1)``; ``pole = (0, 0)`` gives the
    z-axis, i.e. the untrainable Pauli-Z measurement of Fig. 1.
    """
    polar, azimuth = pole[0], pole[1]
    return torch.stack(
        [
            torch.sin(polar) * torch.cos(azimuth),
            torch.sin(polar) * torch.sin(azimuth),
            torch.cos(polar),
        ]
    )
