"""Batched pure-state primitives for layered rotation + controlled-Z circuits.

Conventions used by every function in this module:

- A state tensor has shape ``(trials, 2**num_qubits, inputs)``. ``trials`` is the
  batch of independent circuits (one per trial of the paper) and ``inputs`` is
  the number of input states sent through each circuit.
- Qubit 0 is the most significant bit of the basis-state index.
- Rotation axes are encoded as integers: 0 = X, 1 = Y, 2 = Z.

Speed: the rotations of one layer act on different qubits, so they are fused
into one ``2**g x 2**g`` matrix per group of ``g`` neighbouring qubits and
applied with a single batched matrix product (see :func:`apply_leading_gates`).
This replaces ``g`` passes over the state by one.
"""

from __future__ import annotations

import torch

AXIS_X = 0
AXIS_Y = 1
AXIS_Z = 2
# Largest number of qubits whose rotations are fused into one matrix. Larger
# groups mean fewer passes over the state but more arithmetic per amplitude;
# 3 was the fastest setting measured for this reproduction.
MAX_FUSED_QUBITS = 3


def complex_dtype_for(real_dtype: torch.dtype) -> torch.dtype:
    """Return the complex dtype matching a real floating dtype.

    Parameters
    ----------
    real_dtype : torch.dtype
        ``torch.float32`` or ``torch.float64``.

    Returns
    -------
    torch.dtype
        ``torch.complex64`` or ``torch.complex128``.

    Raises
    ------
    ValueError
        If the dtype has no complex statevector counterpart.
    """
    if real_dtype == torch.float64:
        return torch.complex128
    if real_dtype == torch.float32:
        return torch.complex64
    raise ValueError(
        f"Unsupported dtype {real_dtype}; the simulator needs float32 or float64."
    )


def pauli_matrices(complex_dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    """Return the Pauli matrices stacked as ``(3, 2, 2)`` in X, Y, Z order.

    Parameters
    ----------
    complex_dtype : torch.dtype
        Complex dtype of the simulation.
    device : torch.device
        Device of the simulation.

    Returns
    -------
    torch.Tensor
        Tensor of shape ``(3, 2, 2)``.
    """
    return torch.tensor(
        [
            [[0, 1], [1, 0]],
            [[0, -1j], [1j, 0]],
            [[1, 0], [0, -1]],
        ],
        dtype=complex_dtype,
        device=device,
    )


def basis_bits(num_qubits: int, device: torch.device) -> torch.Tensor:
    """Return the bit of every qubit for every computational basis state.

    Parameters
    ----------
    num_qubits : int
        Number of qubits.
    device : torch.device
        Device of the returned tensor.

    Returns
    -------
    torch.Tensor
        Integer tensor of shape ``(2**num_qubits, num_qubits)``; column ``q`` is
        the bit of qubit ``q`` (qubit 0 = most significant bit).
    """
    indices = torch.arange(2**num_qubits, device=device)
    shifts = torch.arange(num_qubits - 1, -1, -1, device=device)
    return (indices[:, None] >> shifts[None, :]) & 1


def cz_ladder_signs(
    num_qubits: int, real_dtype: torch.dtype, device: torch.device
) -> torch.Tensor:
    """Return the diagonal of the nearest-neighbour controlled-Z ladder.

    The ladder applies CZ on the open chain (0,1), (1,2), ..., (n-2, n-1). All
    these gates are diagonal, so the whole ladder is one vector of +-1 signs and
    is its own inverse.

    Parameters
    ----------
    num_qubits : int
        Number of qubits.
    real_dtype : torch.dtype
        Real dtype of the simulation.
    device : torch.device
        Device of the simulation.

    Returns
    -------
    torch.Tensor
        Real tensor of shape ``(2**num_qubits,)`` with entries +1 or -1.
    """
    bits = basis_bits(num_qubits, device)
    adjacent_ones = (bits[:, :-1] * bits[:, 1:]).sum(dim=1)
    return (1 - 2 * (adjacent_ones % 2)).to(real_dtype)


def qubit_groups(num_qubits: int, max_group_size: int) -> list[list[int]]:
    """Split the qubits 0..n-1 into consecutive groups of balanced size.

    Parameters
    ----------
    num_qubits : int
        Number of qubits.
    max_group_size : int
        Largest allowed group.

    Returns
    -------
    list[list[int]]
        Consecutive groups covering every qubit once, e.g. ``[[0, 1, 2, 3],
        [4, 5, 6]]`` for 7 qubits and a maximum of 5.
    """
    num_groups = -(-num_qubits // max_group_size)
    base_size, remainder = divmod(num_qubits, num_groups)
    groups = []
    start = 0
    for group_index in range(num_groups):
        size = base_size + (1 if group_index < remainder else 0)
        groups.append(list(range(start, start + size)))
        start += size
    return groups


def rotation_gates(
    axes: torch.Tensor,
    angles: torch.Tensor,
    paulis: torch.Tensor,
    angle_scale: float,
) -> torch.Tensor:
    """Build single-qubit rotations ``exp(-i * angle_scale * angle * V)``.

    ``V`` is the Pauli matrix selected by ``axes``. ``angle_scale = 1`` is the
    convention written in the paper (Eq. 1); ``angle_scale = 0.5`` is the usual
    half-angle convention.

    Parameters
    ----------
    axes : torch.Tensor
        Integer tensor of any shape ``S`` with values in {0, 1, 2}.
    angles : torch.Tensor
        Real tensor of shape ``S``.
    paulis : torch.Tensor
        Output of :func:`pauli_matrices`.
    angle_scale : float
        Multiplier applied to the angle inside the exponential.

    Returns
    -------
    torch.Tensor
        Complex tensor of shape ``S + (2, 2)``.
    """
    scaled_angles = angle_scale * angles
    cosines = torch.cos(scaled_angles).to(paulis.dtype)[..., None, None]
    sines = torch.sin(scaled_angles).to(paulis.dtype)[..., None, None]
    identity = torch.eye(2, dtype=paulis.dtype, device=paulis.device)
    return cosines * identity - 1j * sines * paulis[axes]


def fuse_gates(gates: torch.Tensor) -> torch.Tensor:
    """Fuse per-qubit gates of one group into their tensor product.

    Parameters
    ----------
    gates : torch.Tensor
        Complex tensor ``(trials, group_size, 2, 2)``; entry ``[:, p]`` acts on
        the ``p``-th qubit of the group.

    Returns
    -------
    torch.Tensor
        Complex tensor ``(trials, 2**group_size, 2**group_size)``; the first
        qubit of the group is the most significant bit.
    """
    trials = gates.shape[0]
    fused = gates[:, 0]
    for position in range(1, gates.shape[1]):
        size = fused.shape[1]
        fused = torch.einsum("bij,bkl->bikjl", fused, gates[:, position]).reshape(
            trials, 2 * size, 2 * size
        )
    return fused


def apply_leading_gates(state: torch.Tensor, fused_gates: torch.Tensor) -> torch.Tensor:
    """Apply a fused gate to the leading qubits, then rotate them to the back.

    After the product, the qubits the gate acted on are moved from the most
    significant to the least significant position. Calling this once per group
    of :func:`qubit_groups`, in order, therefore applies a gate to every qubit
    and returns the state to its original qubit order.

    Parameters
    ----------
    state : torch.Tensor
        Complex tensor ``(trials, dimension, inputs)``.
    fused_gates : torch.Tensor
        Complex tensor ``(trials, G, G)`` acting on the ``log2(G)`` leading
        qubits.

    Returns
    -------
    torch.Tensor
        New state with the same shape and the leading group cycled to the back.
    """
    trials, dimension, inputs = state.shape
    group_dimension = fused_gates.shape[1]
    rest_dimension = dimension // group_dimension
    product = torch.bmm(
        fused_gates, state.reshape(trials, group_dimension, rest_dimension * inputs)
    )
    return (
        product.reshape(trials, group_dimension, rest_dimension, inputs)
        .transpose(1, 2)
        .reshape(trials, dimension, inputs)
    )


def leading_reduced_matrix(
    bra: torch.Tensor, ket: torch.Tensor, group_dimension: int
) -> torch.Tensor:
    """Return ``R[i, j] = sum_rest conj(bra[i, rest]) * ket[j, rest]``.

    ``i`` and ``j`` index the leading qubits; the sum runs over the remaining
    qubits and over the inputs. For an operator ``A`` on the leading qubits,
    ``<bra| A |ket> = sum_ij A[i, j] R[i, j]``.

    Parameters
    ----------
    bra : torch.Tensor
        Complex tensor ``(trials, dimension, inputs)``.
    ket : torch.Tensor
        Complex tensor with the same shape as ``bra``.
    group_dimension : int
        ``2**g`` for ``g`` leading qubits.

    Returns
    -------
    torch.Tensor
        Complex tensor ``(trials, group_dimension, group_dimension)``.
    """
    trials = bra.shape[0]
    return torch.bmm(
        bra.reshape(trials, group_dimension, -1).conj(),
        ket.reshape(trials, group_dimension, -1).transpose(1, 2),
    )


def pauli_matrix_elements_from_reduced(
    reduced: torch.Tensor, group_axes: torch.Tensor, paulis: torch.Tensor
) -> torch.Tensor:
    """Compute ``<bra| V_p |ket>`` for every qubit ``p`` of a group.

    Parameters
    ----------
    reduced : torch.Tensor
        Output of :func:`leading_reduced_matrix`, ``(trials, 2**g, 2**g)``.
    group_axes : torch.Tensor
        Integer tensor ``(trials, g)``: the Pauli axis of each qubit and trial.
    paulis : torch.Tensor
        Output of :func:`pauli_matrices`.

    Returns
    -------
    torch.Tensor
        Complex tensor ``(trials, g)``.
    """
    trials, group_size = group_axes.shape
    elements = []
    for position in range(group_size):
        before = 2**position
        after = 2 ** (group_size - position - 1)
        # Trace out the other qubits of the group to get the 2x2 block of
        # this qubit, then contract it with the per-trial Pauli matrix.
        single_qubit = torch.einsum(
            "bxiyxjy->bij",
            reduced.reshape(trials, before, 2, after, before, 2, after),
        )
        elements.append(
            (paulis[group_axes[:, position]] * single_qubit).sum(dim=(1, 2))
        )
    return torch.stack(elements, dim=1)


def apply_observable(state: torch.Tensor, observable: torch.Tensor) -> torch.Tensor:
    """Apply a Hermitian observable to a batched state.

    Parameters
    ----------
    state : torch.Tensor
        Complex tensor of shape ``(trials, dimension, inputs)``.
    observable : torch.Tensor
        Either the diagonal of the observable, shape ``(dimension,)``, or its
        dense matrix, shape ``(dimension, dimension)``.

    Returns
    -------
    torch.Tensor
        ``observable @ state`` with the same shape as ``state``.

    Raises
    ------
    ValueError
        If ``observable`` is neither a vector nor a matrix.
    """
    if observable.ndim == 1:
        return state * observable[:, None]
    if observable.ndim == 2:
        return torch.matmul(observable.to(state.dtype), state)
    raise ValueError(
        f"Observable must be a diagonal or a matrix, got {observable.ndim} dims."
    )


def expectation_values(state: torch.Tensor, observable: torch.Tensor) -> torch.Tensor:
    """Return ``<state| observable |state>`` for every trial and input.

    Parameters
    ----------
    state : torch.Tensor
        Complex tensor of shape ``(trials, dimension, inputs)``.
    observable : torch.Tensor
        Diagonal or dense observable, see :func:`apply_observable`.

    Returns
    -------
    torch.Tensor
        Real tensor of shape ``(trials, inputs)``.
    """
    if observable.ndim == 1:
        # Diagonal observable: sum of probabilities weighted by the eigenvalues,
        # without building observable @ state.
        probabilities = state.real.square() + state.imag.square()
        return (probabilities * observable[:, None]).sum(dim=1)
    return (state.conj() * apply_observable(state, observable)).sum(dim=1).real
