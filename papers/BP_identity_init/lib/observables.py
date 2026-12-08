"""Observables used by the paper: two-qubit ZZ and the Heisenberg ring."""

from __future__ import annotations

from typing import Any

import torch

from .statevector import basis_bits, complex_dtype_for, pauli_matrices


def zz_diagonal(
    num_qubits: int,
    qubits: tuple[int, int],
    real_dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    """Return the diagonal of ``Z_a Z_b``.

    Parameters
    ----------
    num_qubits : int
        Number of qubits.
    qubits : tuple[int, int]
        The two distinct qubits ``(a, b)`` the observable acts on.
    real_dtype : torch.dtype
        Real dtype of the simulation.
    device : torch.device
        Device of the simulation.

    Returns
    -------
    torch.Tensor
        Real tensor ``(2**num_qubits,)`` with entries +1 or -1.

    Raises
    ------
    ValueError
        If the qubits coincide or are out of range.
    """
    first, second = qubits
    if first == second or not all(0 <= qubit < num_qubits for qubit in qubits):
        raise ValueError(f"Invalid ZZ qubits {qubits} for {num_qubits} qubits.")
    bits = basis_bits(num_qubits, device)
    return ((1 - 2 * bits[:, first]) * (1 - 2 * bits[:, second])).to(real_dtype)


def _embed_two_site_operator(
    left: torch.Tensor, right: torch.Tensor, sites: tuple[int, int], num_qubits: int
) -> torch.Tensor:
    identity = torch.eye(2, dtype=left.dtype, device=left.device)
    operator = torch.ones((1, 1), dtype=left.dtype, device=left.device)
    for qubit in range(num_qubits):
        if qubit == sites[0]:
            factor = left
        elif qubit == sites[1]:
            factor = right
        else:
            factor = identity
        operator = torch.kron(operator, factor)
    return operator


def heisenberg_ring_matrix(
    num_qubits: int,
    coupling_j: float,
    field_h: float,
    real_dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    """Return the dense Heisenberg Hamiltonian of Grant et al., Eq. 12.

    ``H = J sum_{(i,j)} (X_i X_j + Y_i Y_j + Z_i Z_j) + h sum_i Z_i`` on a 1D
    lattice with periodic boundary conditions (edges ``(i, i+1 mod n)``).

    Parameters
    ----------
    num_qubits : int
        Number of sites; at least 3 so that the ring has no double edge.
    coupling_j : float
        Spin-spin coupling ``J``.
    field_h : float
        Magnetic field ``h`` along Z.
    real_dtype : torch.dtype
        Real dtype of the simulation.
    device : torch.device
        Device of the simulation.

    Returns
    -------
    torch.Tensor
        Complex Hermitian tensor ``(2**num_qubits, 2**num_qubits)``.

    Raises
    ------
    ValueError
        If the ring has fewer than 3 sites.
    """
    if num_qubits < 3:
        raise ValueError("The Heisenberg ring needs at least 3 qubits.")
    paulis = pauli_matrices(complex_dtype_for(real_dtype), device)
    identity = torch.eye(2, dtype=paulis.dtype, device=device)
    dimension = 2**num_qubits
    hamiltonian = torch.zeros((dimension, dimension), dtype=paulis.dtype, device=device)
    for site in range(num_qubits):
        neighbour = (site + 1) % num_qubits
        for pauli in paulis:
            hamiltonian += coupling_j * _embed_two_site_operator(
                pauli, pauli, (site, neighbour), num_qubits
            )
        hamiltonian += field_h * _embed_two_site_operator(
            paulis[2], identity, (site, neighbour), num_qubits
        )
    return hamiltonian


def ground_state_energy(hamiltonian: torch.Tensor) -> float:
    """Return the smallest eigenvalue of a dense Hermitian matrix.

    Parameters
    ----------
    hamiltonian : torch.Tensor
        Hermitian tensor ``(dimension, dimension)``.

    Returns
    -------
    float
        Exact ground-state energy from full diagonalization.
    """
    return float(torch.linalg.eigvalsh(hamiltonian)[0])


def build_observable(
    observable_cfg: dict[str, Any],
    num_qubits: int,
    real_dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    """Build the observable named in the configuration.

    Parameters
    ----------
    observable_cfg : dict
        ``{"kind": "zz", "qubits": [a, b]}`` or
        ``{"kind": "heisenberg_ring", "coupling_j": J, "field_h": h}``.
    num_qubits : int
        Number of qubits.
    real_dtype : torch.dtype
        Real dtype of the simulation.
    device : torch.device
        Device of the simulation.

    Returns
    -------
    torch.Tensor
        Diagonal (ZZ) or dense matrix (Heisenberg).

    Raises
    ------
    ValueError
        If the observable kind is unknown.
    """
    kind = observable_cfg["kind"]
    if kind == "zz":
        first, second = observable_cfg["qubits"]
        return zz_diagonal(num_qubits, (first, second), real_dtype, device)
    if kind == "heisenberg_ring":
        return heisenberg_ring_matrix(
            num_qubits,
            float(observable_cfg["coupling_j"]),
            float(observable_cfg["field_h"]),
            real_dtype,
            device,
        )
    raise ValueError(f"Unknown observable kind '{kind}'.")
