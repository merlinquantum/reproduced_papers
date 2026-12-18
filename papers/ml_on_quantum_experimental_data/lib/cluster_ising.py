"""Cluster-Ising ground states by DMRG (S3; paper Fig. 3g, Methods, SI Note 4).

``H_CI = -J sum_i Z_i X_(i+1) Z_(i+2) - h1 sum_i X_i - h2 sum_i X_i X_(i+1)``, J = 1,
open boundary conditions (reproduction choice: the paper's DMRG boundary condition is
unstated; the classifier was trained on a periodic ring).
"""

from __future__ import annotations

import numpy as np
import quimb.tensor as qtn

from .mps import from_quimb, operator_expectation
from .shadows import PAULIS, right_canonical
from .spt import string_order_operators

I2, X, _, Z = PAULIS
MPO_BOND = 5


def cluster_ising_mpo(n_sites: int, h1: float, h2: float, coupling: float = 1.0):
    """Finite-state-machine MPO of ``H_CI`` (open chain), quimb ``lrud`` layout.

    States: 0 = nothing placed, 1 = placed Z (await X), 2 = placed Z X (await Z),
    3 = placed X (await X for the XX term), 4 = term complete.
    """
    w = np.zeros((MPO_BOND, MPO_BOND, 2, 2), dtype=complex)
    w[0, 0] = I2
    w[0, 1] = Z
    w[1, 2] = X
    w[2, 4] = -coupling * Z
    w[0, 3] = X
    w[3, 4] = -h2 * X
    w[0, 4] = -h1 * X
    w[4, 4] = I2
    arrays = [w[0]] + [w] * (n_sites - 2) + [w[:, 4]]
    return qtn.MatrixProductOperator(arrays, shape="lrud")


def dense_hamiltonian(
    n_sites: int, h1: float, h2: float, coupling: float = 1.0
) -> np.ndarray:
    """Dense ``H_CI`` for small-system tests (qubit 0 most significant)."""

    def embed(ops: dict[int, np.ndarray]) -> np.ndarray:
        out = np.array([[1.0 + 0j]])
        for site in range(n_sites):
            out = np.kron(out, ops.get(site, I2))
        return out

    dim = 2**n_sites
    ham = np.zeros((dim, dim), dtype=complex)
    for i in range(n_sites - 2):
        ham -= coupling * embed({i: Z, i + 1: X, i + 2: Z})
    for i in range(n_sites):
        ham -= h1 * embed({i: X})
    for i in range(n_sites - 1):
        ham -= h2 * embed({i: X, i + 1: X})
    return ham


def ground_state(
    n_sites: int,
    h1: float,
    h2: float,
    max_bond: int,
    tol: float = 1e-8,
    max_sweeps: int = 12,
) -> tuple[list[np.ndarray], float]:
    """DMRG2 ground state (bond dimension ramped to ``max_bond``) as a right-canonical MPS."""
    schedule = [b for b in (16, 32, 64) if b < max_bond] + [max_bond]
    solver = qtn.DMRG2(
        cluster_ising_mpo(n_sites, h1, h2), bond_dims=schedule, cutoffs=1e-10
    )
    solver.solve(tol=tol, max_sweeps=max_sweeps, verbosity=0)
    return right_canonical(from_quimb(solver.state)), float(np.real(solver.energy))


def bulk_string_order(tensors: list[np.ndarray], length: int) -> float:
    """String order ``S_ab`` of ``length`` sites centred in the open chain."""
    n_sites = len(tensors)
    start = (n_sites - length) // 2
    return float(
        operator_expectation(
            tensors, string_order_operators(start, length, n_sites)
        ).real
    )


def phase_label(tensors: list[np.ndarray], length: int, threshold: float) -> int:
    """1 (SPT) when the centred long string order exceeds ``threshold`` (reproduction choice)."""
    return int(bulk_string_order(tensors, length) > threshold)
