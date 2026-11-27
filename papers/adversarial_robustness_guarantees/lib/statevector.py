"""Batched statevector primitives for nearest-neighbour qubit circuits.

Conventions used throughout the paper reproduction
-------------------------------------------------
* Qubit 0 is the most significant bit of the computational-basis index, so a
  state of ``n`` qubits reshapes to ``(2,) * n`` with qubit ``q`` on axis ``q``.
* Batched states have shape ``(E, B, 2**n)``: ``E`` independent circuits (an
  ensemble, e.g. the 20 random classifiers of Fig. 2c) and ``B`` input states
  per circuit.
* Gates carry the ensemble axis: single-qubit gates ``(E, 2, 2)``, two-qubit
  gates on the adjacent pair ``(q, q + 1)`` ``(E, 4, 4)`` with qubit ``q`` as
  the more significant factor.
* The classifier measures ``Z`` on qubit 0 (``k = 1`` in Eq. 5 of the paper).
"""

from __future__ import annotations

import math

import torch

PAULI_I = torch.tensor([[1, 0], [0, 1]], dtype=torch.complex128)
PAULI_X = torch.tensor([[0, 1], [1, 0]], dtype=torch.complex128)
PAULI_Y = torch.tensor([[0, -1j], [1j, 0]], dtype=torch.complex128)
PAULI_Z = torch.tensor([[1, 0], [0, -1]], dtype=torch.complex128)
CNOT = torch.tensor(
    [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=torch.complex128
)


def complex_dtype_for(real_dtype: torch.dtype) -> torch.dtype:
    """Return the complex dtype matching a configured real dtype.

    Parameters
    ----------
    real_dtype : torch.dtype
        ``torch.float64`` or ``torch.float32``.

    Returns
    -------
    torch.dtype
        ``torch.complex128`` or ``torch.complex64``.

    Raises
    ------
    ValueError
        If ``real_dtype`` is not a supported floating dtype.
    """
    if real_dtype == torch.float64:
        return torch.complex128
    if real_dtype == torch.float32:
        return torch.complex64
    raise ValueError(f"Unsupported dtype for statevector simulation: {real_dtype}")


def apply_single_qubit_gate(
    states: torch.Tensor, gate: torch.Tensor, qubit: int, n_qubits: int
) -> torch.Tensor:
    """Apply one single-qubit gate per ensemble member to batched states.

    Parameters
    ----------
    states : torch.Tensor
        Shape ``(E, B, 2**n_qubits)``.
    gate : torch.Tensor
        Shape ``(E, 2, 2)``.
    qubit : int
        Target qubit (0 is the most significant bit).
    n_qubits : int
        Number of qubits.

    Returns
    -------
    torch.Tensor
        New states with the same shape as ``states``.
    """
    ensemble, batch = states.shape[:2]
    left = 2**qubit
    right = 2 ** (n_qubits - qubit - 1)
    # Batched matmul over (batch x left) blocks; several times faster than the
    # equivalent einsum on CPU (Phase 03 benchmark in LOG.md).
    psi = states.reshape(ensemble, batch * left, 2, right)
    psi = torch.matmul(gate[:, None], psi)
    return psi.reshape(ensemble, batch, 2**n_qubits)


def apply_two_qubit_gate(
    states: torch.Tensor, gate: torch.Tensor, first_qubit: int, n_qubits: int
) -> torch.Tensor:
    """Apply one gate per ensemble member on qubits ``(first_qubit, first_qubit + 1)``.

    Parameters
    ----------
    states : torch.Tensor
        Shape ``(E, B, 2**n_qubits)``.
    gate : torch.Tensor
        Shape ``(E, 4, 4)``; ``first_qubit`` is the more significant factor.
    first_qubit : int
        Left qubit of the adjacent pair.
    n_qubits : int
        Number of qubits.

    Returns
    -------
    torch.Tensor
        New states with the same shape as ``states``.
    """
    ensemble, batch = states.shape[:2]
    left = 2**first_qubit
    right = 2 ** (n_qubits - first_qubit - 2)
    # Batched matmul over (batch x left) blocks; several times faster than the
    # equivalent einsum on CPU (Phase 03 benchmark in LOG.md).
    psi = states.reshape(ensemble, batch * left, 4, right)
    psi = torch.matmul(gate[:, None], psi)
    return psi.reshape(ensemble, batch, 2**n_qubits)


def z0_expectation(states: torch.Tensor, n_qubits: int) -> torch.Tensor:
    """Return ``<Z>`` on qubit 0 for batched normalised states.

    Parameters
    ----------
    states : torch.Tensor
        Shape ``(E, B, 2**n_qubits)``.
    n_qubits : int
        Number of qubits.

    Returns
    -------
    torch.Tensor
        Real tensor of shape ``(E, B)``.
    """
    half = 2 ** (n_qubits - 1)
    probabilities = states.real**2 + states.imag**2
    return probabilities[..., :half].sum(-1) - probabilities[..., half:].sum(-1)


def apply_z0(states: torch.Tensor, n_qubits: int) -> torch.Tensor:
    """Multiply batched states by ``Z`` on qubit 0."""
    half = 2 ** (n_qubits - 1)
    return torch.cat([states[..., :half], -states[..., half:]], dim=-1)


def product_state(single_qubit_states: torch.Tensor) -> torch.Tensor:
    """Kronecker product of per-qubit states.

    Parameters
    ----------
    single_qubit_states : torch.Tensor
        Shape ``(..., n, 2)``; index ``0`` along ``n`` is qubit 0.

    Returns
    -------
    torch.Tensor
        Shape ``(..., 2**n)``.
    """
    n_qubits = single_qubit_states.shape[-2]
    state = single_qubit_states[..., 0, :]
    for qubit in range(1, n_qubits):
        state = (
            state[..., :, None] * single_qubit_states[..., qubit, None, :]
        ).flatten(-2)
    return state


def u3_matrix(params: torch.Tensor) -> torch.Tensor:
    """General single-qubit unitary ``U(theta, phi, lambda)`` (Methods, Eq. 106).

    Parameters
    ----------
    params : torch.Tensor
        Real tensor of shape ``(..., 3)`` holding ``(theta, phi, lambda)``.

    Returns
    -------
    torch.Tensor
        Complex tensor of shape ``(..., 2, 2)``.
    """
    theta, phi, lam = params.unbind(-1)
    cos = torch.cos(theta / 2)
    sin = torch.sin(theta / 2)
    zero = torch.zeros_like(theta)
    complex_dtype = complex_dtype_for(params.dtype)
    phase_phi = torch.polar(torch.ones_like(phi), phi)
    phase_lam = torch.polar(torch.ones_like(lam), lam)
    phase_both = torch.polar(torch.ones_like(phi), phi + lam)
    top = torch.stack(
        [torch.complex(cos, zero), -phase_lam * sin.to(complex_dtype)], -1
    )
    bottom = torch.stack(
        [phase_phi * sin.to(complex_dtype), phase_both * cos.to(complex_dtype)], -1
    )
    return torch.stack([top, bottom], -2)


def haar_unitary(
    count: int,
    dim: int,
    generator: torch.Generator,
    dtype: torch.dtype = torch.complex128,
) -> torch.Tensor:
    """Sample Haar-random unitaries by QR of complex Ginibre matrices (Mezzadri).

    Parameters
    ----------
    count : int
        Number of unitaries.
    dim : int
        Matrix dimension.
    generator : torch.Generator
        Seeded CPU generator.
    dtype : torch.dtype
        Complex output dtype. Default value is ``torch.complex128``.

    Returns
    -------
    torch.Tensor
        Shape ``(count, dim, dim)``.
    """
    real_dtype = torch.float64 if dtype == torch.complex128 else torch.float32
    real = torch.randn(count, dim, dim, generator=generator, dtype=real_dtype)
    imag = torch.randn(count, dim, dim, generator=generator, dtype=real_dtype)
    ginibre = torch.complex(real, imag) / math.sqrt(2.0)
    q, r = torch.linalg.qr(ginibre)
    diagonal = torch.diagonal(r, dim1=-2, dim2=-1)
    phases = diagonal / diagonal.abs()
    return (q * phases[:, None, :]).to(dtype)


def haar_states(
    shape: tuple[int, ...],
    dim: int,
    generator: torch.Generator,
    dtype: torch.dtype = torch.complex128,
) -> torch.Tensor:
    """Sample Haar-random pure states (normalised complex Gaussian vectors).

    Parameters
    ----------
    shape : tuple of int
        Leading batch shape.
    dim : int
        Hilbert-space dimension.
    generator : torch.Generator
        Seeded CPU generator.
    dtype : torch.dtype
        Complex output dtype. Default value is ``torch.complex128``.

    Returns
    -------
    torch.Tensor
        Shape ``(*shape, dim)`` with unit norm along the last axis.
    """
    real_dtype = torch.float64 if dtype == torch.complex128 else torch.float32
    real = torch.randn(*shape, dim, generator=generator, dtype=real_dtype)
    imag = torch.randn(*shape, dim, generator=generator, dtype=real_dtype)
    state = torch.complex(real, imag)
    return (state / torch.linalg.vector_norm(state, dim=-1, keepdim=True)).to(dtype)
