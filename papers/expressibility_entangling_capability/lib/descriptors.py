"""Expressibility, frame potentials and entangling capability (paper Sec. II).

All functions take pure states of shape ``(n_states, 2 ** n_qubits)``.
"""

from __future__ import annotations

import math

import numpy as np
import torch

HAAR_REFERENCES = ("bin_integral", "bin_center_density")


def pair_fidelities(states: torch.Tensor) -> torch.Tensor:
    """Fidelities ``|<psi_2k|psi_2k+1>|^2`` of consecutive independent states (Eq. 13).

    Parameters
    ----------
    states : torch.Tensor
        Complex tensor of shape ``(2 * n_pairs, dim)``.

    Returns
    -------
    torch.Tensor
        Real tensor of shape ``(n_pairs,)``.
    """
    if states.shape[0] % 2:
        raise ValueError("pair_fidelities needs an even number of states")
    first, second = states[0::2], states[1::2]
    overlaps = torch.sum(first.conj() * second, dim=1)
    return overlaps.abs() ** 2


def haar_fidelity_bin_log_masses(
    dimension: int, n_bins: int, reference: str
) -> np.ndarray:
    """Natural log of the Haar probability mass per histogram bin.

    ``P_Haar(F) = (N - 1)(1 - F)^(N - 2)`` (Sec. II A). Working in log space
    keeps every bin finite: at ``n = 8`` the exact mass of the high-fidelity
    bins (e.g. ``0.05^255``) underflows double precision, which would make
    the KL divergence infinite for any sample landing there.

    Parameters
    ----------
    dimension : int
        Hilbert-space dimension ``N = 2 ** n``.
    n_bins : int
        Number of equal-width bins on ``[0, 1]``.
    reference : str
        ``"bin_integral"`` integrates the density exactly over each bin,
        ``(1 - a)^(N - 1) - (1 - b)^(N - 1)`` for the bin ``[a, b)``;
        ``"bin_center_density"`` uses ``P_Haar(F_center) / n_bins`` (not
        renormalised), a convention used by some third-party implementations.
        The paper does not state which.

    Returns
    -------
    numpy.ndarray
        Array of shape ``(n_bins,)``.
    """
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    lower, upper = edges[:-1], edges[1:]
    if reference == "bin_integral":
        # log[(1-a)^(N-1) (1 - ((1-b)/(1-a))^(N-1))], with ratio 0 for b = 1.
        ratio = (1.0 - upper) / (1.0 - lower)
        return (dimension - 1) * np.log(1.0 - lower) + np.log1p(
            -(ratio ** (dimension - 1))
        )
    if reference == "bin_center_density":
        centers = 0.5 * (lower + upper)
        return (
            np.log(dimension - 1)
            + (dimension - 2) * np.log(1.0 - centers)
            - np.log(n_bins)
        )
    raise ValueError(f"Unknown Haar reference '{reference}'. Known: {HAAR_REFERENCES}")


def haar_fidelity_bin_masses(dimension: int, n_bins: int, reference: str) -> np.ndarray:
    """Haar probability mass per bin (may underflow to 0 for large ``N``).

    See :func:`haar_fidelity_bin_log_masses` for the parameters. Use the log
    version for computations; this one is for plotting and artifacts.
    """
    return np.exp(haar_fidelity_bin_log_masses(dimension, n_bins, reference))


def fidelity_histogram(fidelities: np.ndarray, n_bins: int) -> np.ndarray:
    """Normalised histogram of fidelities on ``n_bins`` equal bins over ``[0, 1]``.

    Fidelities are clipped to ``[0, 1]`` first: round-off can push ``F = 1``
    states slightly above 1, which must land in the last bin as in Fig. 1c.
    """
    counts, _ = np.histogram(
        np.clip(fidelities, 0.0, 1.0), bins=n_bins, range=(0.0, 1.0)
    )
    return counts / counts.sum()


def expressibility(
    fidelities: np.ndarray, dimension: int, n_bins: int, reference: str
) -> tuple[float, np.ndarray]:
    """KL divergence ``D_KL(P_PQC || P_Haar)`` with natural log (Eq. 17).

    Empty PQC bins contribute zero (``0 ln 0 = 0``); every Haar bin has finite
    log-mass for ``N >= 2``, so the divergence is always finite.

    Returns
    -------
    tuple of (float, numpy.ndarray)
        The divergence and the normalised PQC histogram.
    """
    pqc = fidelity_histogram(fidelities, n_bins)
    log_haar = haar_fidelity_bin_log_masses(dimension, n_bins, reference)
    support = pqc > 0
    divergence = float(
        np.sum(pqc[support] * (np.log(pqc[support]) - log_haar[support]))
    )
    return divergence, pqc


def frame_potentials(fidelities: np.ndarray, max_moment: int) -> list[float]:
    """Sample estimates ``F^(t) = E[F^t]`` for ``t = 1 .. max_moment`` (Eq. 16)."""
    return [float(np.mean(fidelities**t)) for t in range(1, max_moment + 1)]


def welch_bounds(dimension: int, max_moment: int) -> list[float]:
    """Haar frame potentials ``t! (N - 1)! / (t + N - 1)!`` (Welch bounds)."""
    return [1.0 / math.comb(t + dimension - 1, t) for t in range(1, max_moment + 1)]


def meyer_wallach(states: torch.Tensor, n_qubits: int) -> torch.Tensor:
    """Meyer-Wallach ``Q`` of each state (Eqs. 18-20).

    Uses the identity ``Q = 2 (1 - (1/n) sum_k tr(rho_k^2))`` with ``rho_k`` the
    reduced state of qubit ``k`` (Brennen 2003, ref. [35]); a test checks it
    against the paper's wedge-product definition.

    Parameters
    ----------
    states : torch.Tensor
        Complex tensor of shape ``(n_states, 2 ** n_qubits)``.
    n_qubits : int
        Number of qubits.

    Returns
    -------
    torch.Tensor
        Real tensor of shape ``(n_states,)``.
    """
    tensor = states.reshape((states.shape[0],) + (2,) * n_qubits)
    purity_sum = torch.zeros(
        states.shape[0], dtype=states.real.dtype, device=states.device
    )
    for qubit in range(n_qubits):
        split = tensor.movedim(qubit + 1, 1).reshape(states.shape[0], 2, -1)
        reduced = split @ split.conj().transpose(1, 2)
        purity_sum += (reduced.abs() ** 2).sum(dim=(1, 2))
    return 2.0 * (1.0 - purity_sum / n_qubits)


def single_qubit_linear_entropies(states: torch.Tensor, n_qubits: int) -> torch.Tensor:
    """``2 (1 - tr rho_k^2)`` for every state and qubit, shape ``(n_states, n_qubits)``.

    The Meyer-Wallach ``Q`` is the qubit mean of these values.
    """
    tensor = states.reshape((states.shape[0],) + (2,) * n_qubits)
    columns = []
    for qubit in range(n_qubits):
        split = tensor.movedim(qubit + 1, 1).reshape(states.shape[0], 2, -1)
        reduced = split @ split.conj().transpose(1, 2)
        columns.append(2.0 * (1.0 - (reduced.abs() ** 2).sum(dim=(1, 2))))
    return torch.stack(columns, dim=1).clamp(min=0.0)


def entanglement_power_variant(
    states: torch.Tensor, n_qubits: int, power: float
) -> torch.Tensor:
    """Per-state ``mean_k (2 (1 - tr rho_k^2)) ** power``; diagnostic only, not the paper's Eq. 19.

    ``power = 1`` is the Meyer-Wallach ``Q``. ``power = 1/2`` averages the
    single-qubit I-concurrences ``sqrt(2 (1 - tr rho_k^2))``. Phase 03 found the
    paper's reported entangling capabilities (Table II/III, Fig. 4) agree with
    ``power`` of about 0.5-0.6 rather than 1 (see the README, entangling-capability gap diagnosis).
    """
    return (single_qubit_linear_entropies(states, n_qubits) ** power).mean(dim=1)


def meyer_wallach_haar_mean(dimension: int) -> float:
    """Haar average ``<Q> = (N - 2) / (N + 1)`` (Eq. 22)."""
    return (dimension - 2) / (dimension + 1)


def meyer_wallach_wedge(state: np.ndarray, n_qubits: int) -> float:
    """Reference implementation of Eqs. 18-20 for one state, used by tests."""
    tensor = state.reshape((2,) * n_qubits)
    total = 0.0
    for qubit in range(n_qubits):
        u = np.take(tensor, 0, axis=qubit).reshape(-1)
        v = np.take(tensor, 1, axis=qubit).reshape(-1)
        outer = np.outer(u, v) - np.outer(v, u)
        total += 0.5 * np.sum(np.abs(outer) ** 2)
    return 4.0 / n_qubits * total
