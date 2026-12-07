"""Batched 4-qubit statevector simulator in PyTorch.

State layout: a complex tensor of shape ``(B, 2, 2, 2, 2)``; axis ``q + 1`` is
qubit ``q`` (qubit 0 is the most significant bit of the flattened index). The
simulator is differentiable, so gradients come from autograd.
"""

from __future__ import annotations

import math

import torch

NUM_QUBITS = 4
PIXEL_MAPPINGS = ("rows", "quadrants")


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
    """Rotation about X by ``angle``; returns shape ``angle.shape + (2, 2)``."""
    cos, sin = torch.cos(angle / 2), torch.sin(angle / 2)
    zero = torch.zeros_like(cos)
    real = torch.stack([torch.stack([cos, zero], -1), torch.stack([zero, cos], -1)], -2)
    imag = torch.stack(
        [torch.stack([zero, -sin], -1), torch.stack([-sin, zero], -1)], -2
    )
    return torch.complex(real, imag).to(complex_dtype)


def ry_matrix(angle: torch.Tensor, complex_dtype: torch.dtype) -> torch.Tensor:
    """Rotation about Y by ``angle``; returns shape ``angle.shape + (2, 2)``."""
    cos, sin = torch.cos(angle / 2), torch.sin(angle / 2)
    matrix = torch.stack(
        [torch.stack([cos, -sin], -1), torch.stack([sin, cos], -1)], -2
    )
    return matrix.to(complex_dtype)


def rz_matrix(angle: torch.Tensor, complex_dtype: torch.dtype) -> torch.Tensor:
    """Rotation about Z by ``angle``; returns shape ``angle.shape + (2, 2)``."""
    zero = torch.zeros_like(angle)
    phase_minus = torch.complex(torch.cos(angle / 2), -torch.sin(angle / 2))
    phase_plus = torch.complex(torch.cos(angle / 2), torch.sin(angle / 2))
    off = torch.complex(zero, zero)
    return torch.stack(
        [torch.stack([phase_minus, off], -1), torch.stack([off, phase_plus], -1)], -2
    ).to(complex_dtype)


def universal_single_qubit_matrix(
    angles: torch.Tensor, complex_dtype: torch.dtype
) -> torch.Tensor:
    """Return ``Rz(c) Ry(b) Rx(a)`` for ``angles[..., 0:3] = (a, b, c)``.

    The paper's CU gate (Fig. 2) applies a controlled single-qubit unitary built
    from RX, RY and RZ. The composition order is not stated; this order is our
    choice.
    """
    rx = rx_matrix(angles[..., 0], complex_dtype)
    ry = ry_matrix(angles[..., 1], complex_dtype)
    rz = rz_matrix(angles[..., 2], complex_dtype)
    return rz @ ry @ rx


def pixels_per_qubit(images: torch.Tensor, pixel_mapping: str) -> torch.Tensor:
    """Group the 16 pixels of each 4x4 image into 4 per qubit.

    ``"rows"``: qubit ``q`` gets image row ``q``. ``"quadrants"``: qubit ``q``
    gets the 2x2 block ``(q // 2, q % 2)`` (top-left, top-right, bottom-left,
    bottom-right), read row-major. The paper does not state the mapping.

    Returns
    -------
    torch.Tensor
        Shape ``(B, 4, 4)``: ``[:, qubit, k]`` is the ``k``-th pixel of ``qubit``.
    """
    if pixel_mapping == "rows":
        return images
    if pixel_mapping == "quadrants":
        batch = images.shape[0]
        blocks = images.reshape(
            batch, 2, 2, 2, 2
        )  # (B, block_row, row, block_col, col)
        return blocks.permute(0, 1, 3, 2, 4).reshape(batch, NUM_QUBITS, 4)
    raise ValueError(f"Unknown pixel_mapping '{pixel_mapping}'; use {PIXEL_MAPPINGS}")


def encode_images(
    images: torch.Tensor, complex_dtype: torch.dtype, pixel_mapping: str = "rows"
) -> torch.Tensor:
    """Encode 4x4 images into a 4-qubit product state ``U(x)|0000>``.

    Qubit ``q`` with pixels ``p[q, 0..3]`` (see ``pixels_per_qubit``) is prepared
    as ``Rx(pi p3) Rz(pi p2) Ry(pi p1) Rx(pi p0) |0>``. The paper only says that
    RX, RY and RZ rotations by the data encode the image (Sec. II-A), so the
    pixel-to-qubit mapping and the pi scaling are our assumptions.

    Parameters
    ----------
    images : torch.Tensor
        Real tensor of shape ``(B, 4, 4)`` with values in ``[0, 1]``.
    complex_dtype : torch.dtype
        Complex dtype of the returned state.
    pixel_mapping : str
        ``"rows"`` or ``"quadrants"``. Default value is "rows".

    Returns
    -------
    torch.Tensor
        State of shape ``(B, 2, 2, 2, 2)``.
    """
    if images.shape[-2:] != (NUM_QUBITS, 4):
        raise ValueError(
            f"Expected images of shape (B, 4, 4), got {tuple(images.shape)}"
        )
    angles = math.pi * pixels_per_qubit(images, pixel_mapping)
    batch = images.shape[0]
    qubit_states = []
    for qubit in range(NUM_QUBITS):
        gate = (
            rx_matrix(angles[:, qubit, 3], complex_dtype)
            @ rz_matrix(angles[:, qubit, 2], complex_dtype)
            @ ry_matrix(angles[:, qubit, 1], complex_dtype)
            @ rx_matrix(angles[:, qubit, 0], complex_dtype)
        )
        qubit_states.append(gate[:, :, 0])  # first column = gate |0>
    state = torch.einsum("ba,bc,bd,be->bacde", *qubit_states)
    return state.reshape(batch, 2, 2, 2, 2)


def apply_single_qubit(
    state: torch.Tensor, gate: torch.Tensor, qubit: int
) -> torch.Tensor:
    """Apply a 2x2 ``gate`` to ``qubit`` of every state in the batch."""
    moved = torch.movedim(state, qubit + 1, -1)
    out = moved @ gate.transpose(-1, -2)
    return torch.movedim(out, -1, qubit + 1)


def apply_controlled(
    state: torch.Tensor, gate: torch.Tensor, control: int, target: int
) -> torch.Tensor:
    """Apply ``gate`` to ``target`` when ``control`` is |1>, identity otherwise."""
    applied = apply_single_qubit(state, gate, target)
    mask_shape = [1] * state.dim()
    mask_shape[control + 1] = 2
    control_one = torch.tensor([0.0, 1.0], device=state.device).reshape(mask_shape)
    control_one = control_one.to(state.real.dtype)
    return state * (1 - control_one) + applied * control_one


def pauli_x(complex_dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    """Return the Pauli-X matrix."""
    return torch.tensor([[0, 1], [1, 0]], dtype=complex_dtype, device=device)


def apply_cnot(state: torch.Tensor, control: int, target: int) -> torch.Tensor:
    """Apply CNOT with the given control and target qubits."""
    gate = pauli_x(state.dtype, state.device)
    return apply_controlled(state, gate, control, target)


def z_expectations(state: torch.Tensor) -> torch.Tensor:
    """Return ``<Z_q>`` for every qubit, shape ``(B, 4)``, values in ``[-1, 1]``."""
    probabilities = state.real**2 + state.imag**2
    expectations = []
    for qubit in range(NUM_QUBITS):
        other_axes = tuple(axis for axis in range(1, 5) if axis != qubit + 1)
        marginal = probabilities.sum(dim=other_axes)
        expectations.append(marginal[:, 0] - marginal[:, 1])
    return torch.stack(expectations, dim=1)


def two_qubit_basis_probabilities(state: torch.Tensor) -> torch.Tensor:
    """Return ``<|c><c|>`` on qubits 0 and 1 for ``c = 0..3``, shape ``(B, 4)``.

    ``c = 2 * bit(qubit 0) + bit(qubit 1)``; each row sums to 1.
    """
    probabilities = state.real**2 + state.imag**2
    return probabilities.sum(dim=(3, 4)).reshape(state.shape[0], 4)


def state_fidelity(reference: torch.Tensor, other: torch.Tensor) -> torch.Tensor:
    """Return ``|<reference|other>|^2`` per batch element (paper Eq. 7)."""
    overlap = (reference.conj() * other).reshape(reference.shape[0], -1).sum(dim=1)
    return overlap.real**2 + overlap.imag**2


def entanglement_entropy(state: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Von Neumann entropy (natural log) across the qubits {0,1} | {2,3}.

    The paper's Eq. 4 traces out "the l-th layer", which is not a standard
    bipartition and has no stated thresholds. This standard half-cut entropy is
    our substitute for the entropy metric of Fig. 6.

    Parameters
    ----------
    state : torch.Tensor
        State of shape ``(B, 2, 2, 2, 2)``.
    eps : float
        Floor for squared singular values. Default value is 1e-12.

    Returns
    -------
    torch.Tensor
        Entropy per sample, shape ``(B,)``.
    """
    matrix = state.reshape(state.shape[0], 4, 4)
    squared = torch.linalg.svdvals(matrix) ** 2
    squared = squared.clamp_min(eps)
    return -(squared * torch.log(squared)).sum(dim=1)
