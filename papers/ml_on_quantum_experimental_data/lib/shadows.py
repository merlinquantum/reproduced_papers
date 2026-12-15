"""Classical shadows with Haar U(2) product measurements and the shadow kernel.

Conventions
-----------
- A shadow is ``(bits, unitaries)`` with ``bits`` of shape ``(T, n)`` (uint8) and
  ``unitaries`` of shape ``(T, n, 2, 2)`` (complex128): snapshot ``t`` applied
  ``U_i^(t)`` to qubit ``i`` and read bit ``b_i^(t)`` (paper Eq. 1).
- The single-qubit snapshot is ``sigma = 3 |u><u| - I`` with ``|u> = U^dag |b>``.
- Qubit 0 is the leftmost tensor factor / first MPS site.

Noise (LOG.md decision): an effective local depolarizing channel acts on every
qubit just before measurement, folded into the physical measurement unitary
``U P`` (the recorded shadow keeps ``U``), followed by independent readout flips.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

PAULIS = np.array(
    [[[1, 0], [0, 1]], [[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]],
    dtype=complex,
)


def haar_unitaries(rng: np.random.Generator, size: tuple[int, ...]) -> np.ndarray:
    """Haar-random U(2) matrices, shape ``(*size, 2, 2)`` (QR of a Ginibre matrix)."""
    ginibre = (
        rng.standard_normal((*size, 2, 2)) + 1j * rng.standard_normal((*size, 2, 2))
    ) / np.sqrt(2)
    q, r = np.linalg.qr(ginibre)
    diag = np.diagonal(r, axis1=-2, axis2=-1)
    return q * (diag / np.abs(diag))[..., None, :]


@dataclass(frozen=True)
class MeasurementNoise:
    """Effective pre-measurement depolarizing probability and readout flip probability."""

    depolarizing: float = 0.0
    readout: float = 0.0


def _physical_unitaries(
    unitaries: np.ndarray, noise: MeasurementNoise, rng: np.random.Generator
) -> np.ndarray:
    """Fold a random Pauli (prob. ``depolarizing``, uniform over 4) into ``U``."""
    if noise.depolarizing <= 0:
        return unitaries
    hit = rng.random(unitaries.shape[:-2]) < noise.depolarizing
    labels = np.where(hit, rng.integers(0, 4, size=hit.shape), 0)
    return unitaries @ PAULIS[labels]


def _readout(
    bits: np.ndarray, noise: MeasurementNoise, rng: np.random.Generator
) -> np.ndarray:
    if noise.readout <= 0:
        return bits
    return bits ^ (rng.random(bits.shape) < noise.readout).astype(np.uint8)


# ---------------------------------------------------------------- MPS sampling
def right_canonical(tensors: list[np.ndarray]) -> list[np.ndarray]:
    """Bring an MPS (list of ``(chi_l, 2, chi_r)``) to right-canonical form."""
    tensors = [np.asarray(t, dtype=complex) for t in tensors]
    for site in range(len(tensors) - 1, 0, -1):
        left_dim, phys, right_dim = tensors[site].shape
        q, r = np.linalg.qr(tensors[site].reshape(left_dim, phys * right_dim).T)
        tensors[site] = q.T.reshape(-1, phys, right_dim)
        tensors[site - 1] = np.tensordot(tensors[site - 1], r.T, axes=([2], [0]))
    norm = np.linalg.norm(tensors[0])
    tensors[0] = tensors[0] / norm
    return tensors


def sample_mps(
    tensors: list[np.ndarray],
    unitaries: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample one bitstring per snapshot from a right-canonical MPS.

    Parameters
    ----------
    tensors : list of numpy.ndarray
        Right-canonical MPS, site ``i`` of shape ``(chi_l, 2, chi_r)``.
    unitaries : numpy.ndarray
        Physical measurement unitaries, shape ``(T, n, 2, 2)``.

    Returns
    -------
    numpy.ndarray
        Bits of shape ``(T, n)``.
    """
    n_snapshots, n_sites = unitaries.shape[:2]
    left = np.ones((n_snapshots, 1), dtype=complex)
    bits = np.empty((n_snapshots, n_sites), dtype=np.uint8)
    for site, tensor in enumerate(tensors):
        contracted = np.einsum("tl,lsr->tsr", left, tensor)
        branches = np.einsum("tbs,tsr->tbr", unitaries[:, site], contracted)
        probs = np.sum(np.abs(branches) ** 2, axis=2)
        probs /= probs.sum(axis=1, keepdims=True)
        outcome = (rng.random(n_snapshots) < probs[:, 1]).astype(np.uint8)
        bits[:, site] = outcome
        chosen = branches[np.arange(n_snapshots), outcome]
        left = chosen / np.linalg.norm(chosen, axis=1, keepdims=True)
    return bits


def mps_shadow(
    tensors: list[np.ndarray],
    n_snapshots: int,
    noise: MeasurementNoise,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Noisy classical shadow of a right-canonical MPS state."""
    unitaries = haar_unitaries(rng, (n_snapshots, len(tensors)))
    physical = _physical_unitaries(unitaries, noise, rng)
    bits = _readout(sample_mps(tensors, physical, rng), noise, rng)
    return bits, unitaries


# --------------------------------------------------------- statevector sampling
def sample_statevector(
    state: np.ndarray, unitaries: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """Sample one bitstring per snapshot from an ``n``-qubit statevector.

    Qubit-by-qubit conditional sampling; the conditional state halves at each
    step, so one snapshot costs about two passes over the state.
    """
    n_snapshots, n_qubits = unitaries.shape[:2]
    bits = np.empty((n_snapshots, n_qubits), dtype=np.uint8)
    flat = np.asarray(state).reshape(2, -1)
    for t in range(n_snapshots):
        current = flat
        for qubit in range(n_qubits):
            rotated = unitaries[t, qubit].astype(current.dtype) @ current
            weights = np.einsum("bi,bi->b", rotated.conj(), rotated).real
            p_one = weights[1] / weights.sum()
            outcome = int(rng.random() < p_one)
            bits[t, qubit] = outcome
            if qubit < n_qubits - 1:
                current = rotated[outcome].reshape(2, -1)
    return bits


def statevector_shadow(
    state: np.ndarray,
    n_snapshots: int,
    noise: MeasurementNoise,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Noisy classical shadow of a statevector."""
    n_qubits = int(np.log2(np.asarray(state).size))
    unitaries = haar_unitaries(rng, (n_snapshots, n_qubits))
    physical = _physical_unitaries(unitaries, noise, rng)
    bits = _readout(sample_statevector(state, physical, rng), noise, rng)
    return bits, unitaries


def apply_virtual_gates(unitaries: np.ndarray, gates: np.ndarray) -> np.ndarray:
    """Post-process a shadow of ``rho`` into one of ``V rho V^dag`` (SI Corollary 1).

    ``U -> U V^dag`` per qubit: measuring ``V rho V^dag`` in basis ``U`` is
    measuring ``rho`` in basis ``U V``, so a recorded ``U'`` on ``rho`` equals
    ``U' V^dag`` on ``V rho V^dag``. ``gates`` has shape ``(n, 2, 2)``.
    """
    return unitaries @ np.conj(np.swapaxes(gates, -1, -2))[None]


# ------------------------------------------------------------ shadow estimators
def snapshot_vectors(bits: np.ndarray, unitaries: np.ndarray) -> np.ndarray:
    """``|u> = U^dag |b>`` for every snapshot and qubit, shape ``(T, n, 2)``."""
    rows = np.take_along_axis(unitaries, bits[..., None, None].astype(int), axis=-2)[
        ..., 0, :
    ]
    return rows.conj()


def pauli_snapshot_values(bits: np.ndarray, unitaries: np.ndarray) -> np.ndarray:
    """``Tr(P sigma) = 3 <u|P|u>`` for P = X, Y, Z; shape ``(T, n, 3)``."""
    vectors = snapshot_vectors(bits, unitaries)
    values = np.einsum("tni,pij,tnj->tnp", vectors.conj(), PAULIS[1:], vectors).real
    return 3 * values


def local_pauli_features(
    bits: np.ndarray, unitaries: np.ndarray, periodic: bool
) -> np.ndarray:
    """Shadow estimates of all 1-local and nearest-neighbour 2-local Paulis.

    Baseline features for the classification fair baseline (LOG.md): ``3n``
    single-qubit and ``9 n_bonds`` two-qubit expectation estimates.
    """
    values = pauli_snapshot_values(bits, unitaries)
    n_qubits = values.shape[1]
    singles = values.mean(axis=0).reshape(-1)
    right = np.roll(values, -1, axis=1) if periodic else values[:, 1:]
    left = values if periodic else values[:, :-1]
    pairs = np.einsum("tnp,tnq->npq", left, right) / values.shape[0]
    assert pairs.shape[0] == (n_qubits if periodic else n_qubits - 1)
    return np.concatenate([singles, pairs.reshape(-1)])


def _trace_products(vectors_a: np.ndarray, vectors_b: np.ndarray) -> np.ndarray:
    """``sum_i Tr(sigma_i^(t) sigma'_i^(t'))`` for all ``t, t'``; shape ``(T, T')``.

    ``Tr[(3|u><u| - I)(3|v><v| - I)] = 9 |<u|v>|^2 - 4``.
    """
    overlaps = np.abs(np.einsum("tni,sni->tsn", vectors_a.conj(), vectors_b)) ** 2
    return (9 * overlaps - 4).sum(axis=-1)


def shadow_kernel(
    vectors_a: np.ndarray,
    vectors_b: np.ndarray,
    tau: float,
    gamma: float,
    same_state: bool,
) -> float:
    """Modified shadow kernel (SI SE7) between two shadows.

    ``exp( tau / Z * sum_{t,t'} exp( gamma / n * sum_i Tr(sigma_i^t sigma'_i^t') ) )``.
    For a shadow with itself the ``t = t'`` terms are dropped and
    ``Z = T (T - 1)`` (SE7). Between two different states SE7 is ambiguous
    (PAPER_ANALYSIS §6 item 7); the primary choice keeps every pair with
    ``Z = T T'``.
    """
    n_qubits = vectors_a.shape[1]
    inner = np.exp(gamma / n_qubits * _trace_products(vectors_a, vectors_b))
    if same_state:
        n_snapshots = inner.shape[0]
        total = inner.sum() - np.trace(inner)
        normalizer = n_snapshots * (n_snapshots - 1)
    else:
        total = inner.sum()
        normalizer = inner.size
    return float(np.exp(tau * total / normalizer))


def shadow_gram(
    vectors_rows: list[np.ndarray],
    vectors_cols: list[np.ndarray] | None,
    tau: float,
    gamma: float,
) -> np.ndarray:
    """Kernel matrix between two lists of shadows (symmetric when ``cols`` is None)."""
    symmetric = vectors_cols is None
    cols = vectors_rows if symmetric else vectors_cols
    gram = np.empty((len(vectors_rows), len(cols)))
    for i, va in enumerate(vectors_rows):
        start = i if symmetric else 0
        for j in range(start, len(cols)):
            value = shadow_kernel(
                va, cols[j], tau, gamma, same_state=symmetric and i == j
            )
            gram[i, j] = value
            if symmetric:
                gram[j, i] = value
    return gram
