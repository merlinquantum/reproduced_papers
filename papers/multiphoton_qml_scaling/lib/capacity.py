"""Learning capacity of linear optical circuits: data quantum Fisher information.

Implements paper Eq. 4 (DQFIM), Eq. 5 (maximal rank), Eq. 6 (closed form) and Eq. 7
(critical training-set size) of Wang et al., arXiv:2511.21951.

For training states ``|psi_l(theta)> = U(theta) S_l |n>`` and the mixture
``rho_L = (1/L) sum_l |phi_l><phi_l|``, Eq. 4 reads, with ``|d_i psi_l> =
d|psi_l>/d theta_i``,

    Q_ij = 4 Re[ avg_l <d_i psi_l | d_j psi_l>
                 - conj(avg_l <psi_l | d_i psi_l>) avg_l <psi_l | d_j psi_l> ].

The authors compute the same matrix as the Hessian of
``2 - 2 |avg_l <psi_l(theta_0)|psi_l(theta)>|^2`` (``fig2/generate_dqfim_data.py``);
the two expressions are identical at ``theta = theta_0``.

Two estimators are provided:

* :func:`circuit_dqfim_rank`: the authors' construction. A random sequence of MZIs on
  random mode pairs (no immediate repeats), parameters uniform in [0, 2 pi), full
  Fock output space including bunching, Jacobian by forward-mode autodiff.
* :func:`maximal_dqfim_rank`: the ``K -> infinity`` plateau ``R_L`` of Eq. 5 computed
  exactly. The tangent vectors of a circuit are ``U i G_k |phi_l>`` with effective
  one-body generators ``G_k``; for a deep generic mesh they span the Fock
  representation of u(m), so the maximal rank is the rank of Eq. 4 evaluated over the
  ``m^2`` Hermitian one-body generators ``sum_ij h_ij a_i^dagger a_j``.
"""

from __future__ import annotations

import logging
import math
import random

import numpy as np
import scipy.sparse as sp
import torch

from .photonics import (
    COMPLEX_DTYPE,
    REAL_DTYPE,
    fock_amplitudes,
    fock_basis,
    haar_unitary,
    mzi_mesh_unitary,
)

logger = logging.getLogger(__name__)


def eq6_maximal_rank(n_modes: int, n_photons: int, n_data: int) -> int:
    """Closed-form maximal learning capacity ``R_L(n, m)`` of paper Eq. 6.

    The paper states the ``nL <= m`` branch as an upper bound; this function returns
    the bound's value.
    """
    single_state = 1 if n_data == 1 else 0
    if n_photons * n_data <= n_modes:
        return (
            2 * n_modes * n_photons * n_data
            - (n_photons * n_data) ** 2
            - 1
            - (n_photons - 1) * single_state
        )
    return n_modes**2 - 1 - (n_modes - 1) * single_state


def eq7_critical_data_size(n_modes: int, n_photons: int) -> int:
    """Critical training-set size ``L_c = ceil((m - 1) / n) + 1`` of paper Eq. 7."""
    return math.ceil((n_modes - 1) / n_photons) + 1


def collision_free_input(n_modes: int, n_photons: int) -> tuple[int, ...]:
    """Input ``|1, ..., 1, 0, ..., 0>`` with ``n_photons`` leading ones (Eq. 2)."""
    if not 0 < n_photons <= n_modes:
        raise ValueError(
            f"need 0 < n_photons <= n_modes, got n={n_photons}, m={n_modes}"
        )
    return tuple([1] * n_photons + [0] * (n_modes - n_photons))


def random_mode_pairs(
    n_modes: int, n_mzis: int, rng: random.Random
) -> list[tuple[int, int]]:
    """Random MZI placement of the authors' ``random_modes_list`` (no immediate repeat)."""
    all_pairs = [(i, j) for i in range(n_modes - 1) for j in range(i + 1, n_modes)]
    pairs: list[tuple[int, int]] = []
    previous = None
    while len(pairs) < n_mzis:
        choice = rng.choice(all_pairs)
        if choice != previous:
            pairs.append(choice)
            previous = choice
    return pairs


def dqfim_from_states(states: torch.Tensor, jacobians: torch.Tensor) -> torch.Tensor:
    """Evaluate Eq. 4 from states and their parameter derivatives.

    Parameters
    ----------
    states : torch.Tensor
        Complex ``(L, D)`` training states ``|psi_l>``.
    jacobians : torch.Tensor
        Complex ``(L, D, K)`` derivatives ``d|psi_l>/d theta_k``.

    Returns
    -------
    torch.Tensor
        Real symmetric ``(K, K)`` DQFIM.
    """
    gram = torch.einsum("ldi,ldj->ij", jacobians.conj(), jacobians) / states.shape[0]
    berry = torch.einsum("ld,ldk->k", states.conj(), jacobians) / states.shape[0]
    return 4 * (gram - torch.outer(berry.conj(), berry)).real


def matrix_rank(matrix: torch.Tensor, threshold: float) -> tuple[int, dict[str, float]]:
    """Count eigenvalues above an absolute threshold, as the authors do (1e-10).

    Returns
    -------
    tuple
        The rank and a spectrum summary (largest eigenvalue, smallest kept
        eigenvalue, largest discarded eigenvalue) to document the spectral gap.
    """
    eigenvalues = torch.linalg.eigvalsh(matrix.to(REAL_DTYPE))
    kept = eigenvalues[eigenvalues > threshold]
    dropped = eigenvalues[eigenvalues <= threshold]
    summary = {
        "largest_eigenvalue": float(eigenvalues.max()),
        "smallest_kept_eigenvalue": float(kept.min()) if kept.numel() else float("nan"),
        "largest_dropped_eigenvalue": float(dropped.max())
        if dropped.numel()
        else float("nan"),
    }
    return int(kept.numel()), summary


def circuit_dqfim_rank(
    n_modes: int,
    n_photons: int,
    n_mzis: int,
    n_data: int,
    seed: int,
    threshold: float,
) -> tuple[int, dict[str, float]]:
    """DQFIM rank of one random circuit with ``K = 2 * n_mzis`` parameters.

    Reproduces ``calc_dqfim_rank`` / ``calc_qfim_rank`` of the authors' Fig. 2 code:
    random placement and parameters from ``seed``, ``n_data`` Haar-random data
    unitaries applied before the trainable circuit, collision-free input with
    leading photons, full output space with bunching.

    Returns
    -------
    tuple
        Rank and spectrum summary (see :func:`matrix_rank`).
    """
    placement_rng = random.Random(seed)
    torch_generator = torch.Generator().manual_seed(seed)
    numpy_generator = np.random.default_rng(seed)
    pairs = random_mode_pairs(n_modes, n_mzis, placement_rng)
    parameters = (
        torch.rand(2 * n_mzis, generator=torch_generator, dtype=REAL_DTYPE)
        * 2
        * math.pi
    )
    data_unitaries = torch.as_tensor(
        np.stack([haar_unitary(n_modes, numpy_generator) for _ in range(n_data)]),
        dtype=COMPLEX_DTYPE,
    )
    input_occupation = collision_free_input(n_modes, n_photons)
    output_basis = fock_basis(n_modes, n_photons, bunching=True)

    def states_of(params: torch.Tensor) -> torch.Tensor:
        trainable = mzi_mesh_unitary(n_modes, pairs, params[:n_mzis], params[n_mzis:])
        return fock_amplitudes(
            trainable @ data_unitaries, input_occupation, output_basis
        )

    states = states_of(parameters)
    jacobian_real = torch.func.jacfwd(lambda p: torch.view_as_real(states_of(p)))(
        parameters
    )
    jacobians = torch.view_as_complex(jacobian_real.movedim(-1, -2).contiguous())
    return matrix_rank(dqfim_from_states(states, jacobians), threshold)


def one_body_operators(
    basis: tuple[tuple[int, ...], ...], n_modes: int
) -> dict[tuple[int, int], sp.csr_matrix]:
    """Sparse Fock-space matrices of ``a_i^dagger a_j`` on a fixed-photon-number basis."""
    index = {occupation: k for k, occupation in enumerate(basis)}
    dimension = len(basis)
    operators: dict[tuple[int, int], sp.csr_matrix] = {}
    for i in range(n_modes):
        for j in range(n_modes):
            rows, cols, values = [], [], []
            for column, occupation in enumerate(basis):
                if occupation[j] == 0:
                    continue
                target = list(occupation)
                if i == j:
                    value = float(occupation[j])
                else:
                    value = math.sqrt(occupation[j] * (occupation[i] + 1))
                    target[j] -= 1
                    target[i] += 1
                rows.append(index[tuple(target)])
                cols.append(column)
                values.append(value)
            operators[(i, j)] = sp.csr_matrix(
                (np.asarray(values), (np.asarray(rows), np.asarray(cols))),
                shape=(dimension, dimension),
            )
    return operators


def hermitian_generators(
    operators: dict[tuple[int, int], sp.csr_matrix], n_modes: int
) -> list[sp.csr_matrix]:
    """Real basis of the ``m^2`` Hermitian one-body generators of u(m)."""
    generators = [operators[(i, i)] for i in range(n_modes)]
    for i in range(n_modes):
        for j in range(i + 1, n_modes):
            generators.append(operators[(i, j)] + operators[(j, i)])
            generators.append(-1j * (operators[(i, j)] - operators[(j, i)]))
    return generators


def maximal_dqfim_rank(
    n_modes: int,
    n_photons: int,
    n_data: int,
    seed: int,
    threshold: float,
) -> tuple[int, dict[str, float]]:
    """Maximal DQFIM rank ``R_L(n, m)`` (Eq. 5) over the full u(m) generator basis.

    Parameters
    ----------
    n_modes, n_photons, n_data : int
        ``m``, ``n`` and ``L``.
    seed : int
        Seed for the Haar-random data unitaries ``S_l``.
    threshold : float
        Absolute eigenvalue threshold for the rank.

    Returns
    -------
    tuple
        Rank and spectrum summary (see :func:`matrix_rank`).
    """
    numpy_generator = np.random.default_rng(seed)
    basis = fock_basis(n_modes, n_photons, bunching=True)
    input_occupation = collision_free_input(n_modes, n_photons)
    generators = hermitian_generators(one_body_operators(basis, n_modes), n_modes)
    n_generators = len(generators)
    gram = np.zeros((n_generators, n_generators), dtype=np.complex128)
    berry = np.zeros(n_generators, dtype=np.complex128)
    for _ in range(n_data):
        data_unitary = torch.as_tensor(
            haar_unitary(n_modes, numpy_generator), dtype=COMPLEX_DTYPE
        )
        state = fock_amplitudes(data_unitary, input_occupation, basis).numpy()
        tangent = np.stack(
            [generator @ state for generator in generators], axis=1
        )  # (D, G)
        gram += tangent.conj().T @ tangent
        berry += state.conj() @ tangent
    gram /= n_data
    berry /= n_data
    dqfim = 4 * (gram - np.outer(berry.conj(), berry)).real
    return matrix_rank(torch.as_tensor(dqfim), threshold)
