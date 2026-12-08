"""Batched 4-qubit statevector simulator for the SlimQFL QNN/QSNN (paper Figs. 2-3).

States have shape ``(devices, batch, 2 ** num_qubits)``: every federated device
of a round is simulated in one tensor, each with its own parameters. Basis
ordering: qubit 0 is the most significant bit of the basis index.

Gate conventions (torchquantum / Qiskit): RX(a) = exp(-i a X / 2),
RY(a) = exp(-i a Y / 2), RZ(a) = exp(-i a Z / 2).

Adapted from the gate helpers of ``papers/sqfl_satellite_ground/lib/simulator.py``
(same repository), rewritten for a device batch dimension and fused rotations.
"""

from __future__ import annotations

import torch


def complex_dtype_for(real_dtype: torch.dtype) -> torch.dtype:
    """Return the complex dtype matching a real float dtype."""
    if real_dtype == torch.float32:
        return torch.complex64
    if real_dtype == torch.float64:
        return torch.complex128
    raise ValueError(f"Unsupported simulation dtype {real_dtype}")


def rx_matrix(angle: torch.Tensor) -> torch.Tensor:
    """RX rotation matrices with shape ``angle.shape + (2, 2)``."""
    cos = torch.cos(angle / 2)
    sin = torch.sin(angle / 2)
    zero = torch.zeros_like(cos)
    real = torch.stack([torch.stack([cos, zero], -1), torch.stack([zero, cos], -1)], -2)
    imag = torch.stack(
        [torch.stack([zero, -sin], -1), torch.stack([-sin, zero], -1)], -2
    )
    return torch.complex(real, imag)


def ry_matrix(angle: torch.Tensor) -> torch.Tensor:
    """RY rotation matrices with shape ``angle.shape + (2, 2)``."""
    cos = torch.cos(angle / 2)
    sin = torch.sin(angle / 2)
    real = torch.stack([torch.stack([cos, -sin], -1), torch.stack([sin, cos], -1)], -2)
    return torch.complex(real, torch.zeros_like(real))


def rz_matrix(angle: torch.Tensor) -> torch.Tensor:
    """RZ rotation matrices with shape ``angle.shape + (2, 2)``."""
    cos = torch.cos(angle / 2)
    sin = torch.sin(angle / 2)
    zero = torch.zeros_like(cos)
    real = torch.stack([torch.stack([cos, zero], -1), torch.stack([zero, cos], -1)], -2)
    imag = torch.stack(
        [torch.stack([-sin, zero], -1), torch.stack([zero, sin], -1)], -2
    )
    return torch.complex(real, imag)


def apply_single_qubit(
    state: torch.Tensor, gate: torch.Tensor, qubit: int, num_qubits: int
) -> torch.Tensor:
    """Apply one 2x2 gate per (device, sample) to ``qubit``.

    Parameters
    ----------
    state : torch.Tensor
        Complex state of shape ``(devices, batch, 2 ** num_qubits)``.
    gate : torch.Tensor
        Complex gates broadcastable to ``(devices, batch, 2, 2)``.
    qubit : int
        Target qubit (0 = most significant bit).
    num_qubits : int
        Number of qubits.

    Returns
    -------
    torch.Tensor
        New state with the same shape.
    """
    devices, batch, dim = state.shape
    left = 2**qubit
    right = 2 ** (num_qubits - qubit - 1)
    view = state.reshape(devices, batch, left, 2, right)
    gate = gate.expand(devices, batch, 2, 2)
    out = torch.einsum("dbij,dbajc->dbaic", gate, view)
    return out.reshape(devices, batch, dim)


def cnot_permutation(control: int, target: int, num_qubits: int) -> torch.Tensor:
    """Basis-index permutation implementing CNOT(control -> target)."""
    dim = 2**num_qubits
    perm = torch.arange(dim)
    control_bit = 1 << (num_qubits - 1 - control)
    target_bit = 1 << (num_qubits - 1 - target)
    flips = (perm & control_bit) != 0
    perm[flips] = perm[flips] ^ target_bit
    return perm


def cnot_ring_permutation(num_qubits: int) -> torch.Tensor:
    """Permutation for the CNOT ring 0->1, 1->2, ..., (q-1)->0 applied in order.

    ``new_state = state[..., perm]`` applies the whole ring. Each CNOT is an
    involution, so gathering with the composed index map is exact.
    """
    dim = 2**num_qubits
    perm = torch.arange(dim)
    for control in range(num_qubits):
        target = (control + 1) % num_qubits
        single = cnot_permutation(control, target, num_qubits)
        # new[i] = old[single[i]] after this gate; compose gathers in order.
        perm = perm[single]
    return perm


ENCODER_LAYOUTS = ("row", "column")


def encode_features(
    features: torch.Tensor, num_qubits: int, cdtype, layout: str
) -> torch.Tensor:
    """Angle-encode 4 pixels per qubit (row-wise variant of ``4x4_ryzxy``).

    Pixel ``p`` of row ``q`` (features[..., 4 q + p]) is applied to qubit ``q``
    as RY, RZ, RX, RY for p = 0, 1, 2, 3, with rotation angle ``pi * pixel``.
    The gate sequence is torchquantum's ``4x4_ryzxy``, but torchquantum assigns
    pixel ``4 r + k`` to wire ``k`` (wire k gets image column k, gate r per
    row), so this encoder equals torchquantum's applied to the transposed
    image. The layout was mislabelled as torchquantum's until 2026-12-08 and
    every stored result uses this row-wise layout (LOG.md, "Cross-reproduction
    findings"). The scale ``pi`` maps pixels in [0, 1] to [0, pi] (declared
    choice, LOG.md Reproducibility Assessment).

    Parameters
    ----------
    features : torch.Tensor
        Real tensor ``(devices, batch, 4 * num_qubits)`` with values in [0, 1].
    num_qubits : int
        Number of qubits.
    cdtype : torch.dtype
        Complex dtype of the state.
    layout : str
        ``"row"`` (qubit q gets image row q; every result before 2026-12-08)
        or ``"column"`` (torchquantum's own ``4x4_ryzxy``: wire q gets pixels
        q, q + 4, q + 8, q + 12, i.e. image column q, gate r for image row r).

    Returns
    -------
    torch.Tensor
        Encoded state ``(devices, batch, 2 ** num_qubits)``.

    Raises
    ------
    ValueError
        If the feature count or the layout is invalid.
    """
    devices, batch, num_features = features.shape
    if num_features != 4 * num_qubits:
        raise ValueError(f"Expected {4 * num_qubits} features, got {num_features}")
    if layout not in ENCODER_LAYOUTS:
        raise ValueError(
            f"Unknown encoder layout {layout!r}; expected {ENCODER_LAYOUTS}"
        )
    if layout == "column":
        # Transposing the 4 x num_qubits pixel grid turns torchquantum's
        # stride layout into the row layout handled below.
        features = (
            features.reshape(devices, batch, 4, num_qubits)
            .transpose(-1, -2)
            .reshape(devices, batch, num_features)
        )
    angles = torch.pi * features.reshape(devices, batch, num_qubits, 4)
    # Fused per-qubit gate: last applied rotation is leftmost.
    fused = (
        ry_matrix(angles[..., 3])
        @ rx_matrix(angles[..., 2])
        @ rz_matrix(angles[..., 1])
        @ ry_matrix(angles[..., 0])
    ).to(cdtype)
    # |0...0> is a product state, so the encoded state is the Kronecker product
    # of each qubit's first column.
    columns = fused[..., :, 0]  # (devices, batch, qubits, 2)
    state = columns[:, :, 0, :]
    for qubit in range(1, num_qubits):
        state = (state.unsqueeze(-1) * columns[:, :, qubit, :].unsqueeze(-2)).reshape(
            devices, batch, -1
        )
    return state


def apply_pqc(
    state: torch.Tensor, angles: torch.Tensor, ring_perm: torch.Tensor
) -> torch.Tensor:
    """Apply the PQC of Figs. 2-3: per layer RX, RY, RZ on every qubit, then a CNOT ring.

    Parameters
    ----------
    state : torch.Tensor
        ``(devices, batch, 2 ** q)`` complex state.
    angles : torch.Tensor
        Real angles ``(devices, layers, q, 3)`` (RX, RY, RZ per qubit).
    ring_perm : torch.Tensor
        Output of :func:`cnot_ring_permutation`.

    Returns
    -------
    torch.Tensor
        Evolved state.
    """
    num_qubits = angles.shape[2]
    fused = (
        rz_matrix(angles[..., 2])
        @ ry_matrix(angles[..., 1])
        @ rx_matrix(angles[..., 0])
    ).to(state.dtype)  # (devices, layers, q, 2, 2)
    for layer in range(angles.shape[1]):
        for qubit in range(num_qubits):
            gate = fused[:, layer, qubit].unsqueeze(1)
            state = apply_single_qubit(state, gate, qubit, num_qubits)
        state = state[..., ring_perm]
    return state


def pauli_z_x_expectations(
    state: torch.Tensor, num_qubits: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-qubit <Z_k> and <X_k> of a batched pure state.

    Returns
    -------
    tuple of torch.Tensor
        Two real tensors ``(devices, batch, num_qubits)``.
    """
    devices, batch, _ = state.shape
    z_values = []
    x_values = []
    for qubit in range(num_qubits):
        view = state.reshape(devices, batch, 2**qubit, 2, -1)
        zero = view[:, :, :, 0, :]
        one = view[:, :, :, 1, :]
        z_values.append((zero.abs() ** 2 - one.abs() ** 2).sum(dim=(-1, -2)))
        x_values.append(2 * (zero.conj() * one).real.sum(dim=(-1, -2)))
    return torch.stack(z_values, -1), torch.stack(x_values, -1)


def pole_observables(
    z_values: torch.Tensor, x_values: torch.Tensor, pole: torch.Tensor
) -> torch.Tensor:
    """Trainable-measurement expectation <M_theta_k> (paper Eqs. 12-16).

    Eq. 14 multiplied out gives M_theta = R(theta/2)^T Z R(theta/2)
    = cos(theta) Z - sin(theta) X (Eq. 13's printed bottom-right sign is a typo:
    as printed it would not be a +-1 observable). theta = 0 is the plain Z
    readout of the QNN (Fig. 2).

    Parameters
    ----------
    z_values, x_values : torch.Tensor
        ``(devices, batch, q)`` per-qubit expectations.
    pole : torch.Tensor
        ``(devices, q)`` pole angles.

    Returns
    -------
    torch.Tensor
        ``(devices, batch, q)`` observables in [-1, 1].
    """
    pole = pole.unsqueeze(1)
    return torch.cos(pole) * z_values - torch.sin(pole) * x_values
