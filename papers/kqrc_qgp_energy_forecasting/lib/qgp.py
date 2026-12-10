"""QGP: Gaussian process with a projected quantum kernel (Sec. II C, Fig. 2, Eqs. 17-20).

Feature map on n qubits, one per customer (Fig. 2): |0..0> -> H on every qubit ->
RY(x_i) -> CNOT ladder CNOT(0,1), CNOT(1,2), ..., CNOT(n-2,n-1) -> RX(x_i) (re-upload) ->
CNOT ladder -> RY(theta_i) (trainable). x_i = angle_scale * scaled input of customer i.

Projected kernel (Eq. 18, k = 2): K(x, x') = (1/|P|) sum_{(i,j) in P} Tr[rho_ij(x) rho_ij(x')],
with P the qubit pairs coupled by the circuit (adjacent pairs, Sec. II C 4) or all pairs.
The 1/|P| normalization is a declared choice (the paper gives none).

**Note (tested).** The trainable RY(theta) layer acts as the same local unitary R on
rho_ij(x) and rho_ij(x'), and Tr[(R rho R^dag)(R rho' R^dag)] = Tr[rho rho'], so this kernel
does not depend on theta: its theta-gradient is exactly zero, and fitting
"theta and sigma^2" (Eq. 16) only fits sigma^2. theta is kept in the code exactly as in
the paper so that this is visible, not assumed.

Two exact simulators of the pre-theta reduced states:
* ``statevector_pair_rdms``: torch statevector, any pair set, small n;
* ``mps_adjacent_rdms``: matrix-product state for the ladder circuit (bond dimension
  stays small; truncation only below 1e-14 relative), adjacent pairs, any n (100 qubits).
"""

from __future__ import annotations

import itertools

import numpy as np
import torch

H = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
CNOT = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=complex)


def ry(t: float) -> np.ndarray:
    c, s = np.cos(t / 2), np.sin(t / 2)
    return np.array([[c, -s], [s, c]], dtype=complex)


def rx(t: float) -> np.ndarray:
    c, s = np.cos(t / 2), np.sin(t / 2)
    return np.array([[c, -1j * s], [-1j * s, c]], dtype=complex)


def adjacent_pairs(n: int) -> list[tuple[int, int]]:
    return [(i, i + 1) for i in range(n - 1)]


def all_pairs(n: int) -> list[tuple[int, int]]:
    return list(itertools.combinations(range(n), 2))


# --------------------------------------------------------------------------- statevector


def _apply_1q(state: np.ndarray, gate: np.ndarray, q: int, n: int) -> np.ndarray:
    view = state.reshape(2**q, 2, 2 ** (n - q - 1))
    return np.einsum("ij,ajc->aic", gate, view).reshape(-1)


def _apply_cnot(state: np.ndarray, c: int, t: int, n: int) -> np.ndarray:
    view = state.reshape([2] * n).copy()
    idx = [slice(None)] * n
    idx[c] = 1
    sub = view[tuple(idx)]
    axis_t = t if t < c else t - 1
    view[tuple(idx)] = np.flip(sub, axis=axis_t)
    return view.reshape(-1)


def feature_state(x: np.ndarray) -> np.ndarray:
    """Pre-theta statevector |psi(x)> of the Fig. 2 feature map (small n)."""
    n = len(x)
    state = np.zeros(2**n, dtype=complex)
    state[0] = 1.0
    for q in range(n):
        state = _apply_1q(state, ry(x[q]) @ H, q, n)
    for q in range(n - 1):
        state = _apply_cnot(state, q, q + 1, n)
    for q in range(n):
        state = _apply_1q(state, rx(x[q]), q, n)
    for q in range(n - 1):
        state = _apply_cnot(state, q, q + 1, n)
    return state


def statevector_pair_rdms(X: np.ndarray, pairs) -> np.ndarray:
    """Pre-theta two-qubit reduced states, shape (N, |P|, 4, 4)."""
    N, n = X.shape
    out = np.empty((N, len(pairs), 4, 4), dtype=complex)
    for a in range(N):
        psi = feature_state(X[a]).reshape([2] * n)
        for p, (i, j) in enumerate(pairs):
            rest = [k for k in range(n) if k not in (i, j)]
            m = np.transpose(psi, [i, j] + rest).reshape(4, -1)
            out[a, p] = m @ m.conj().T
    return out


# --------------------------------------------------------------------------- MPS


def _mps_1q(mps: list, gate: np.ndarray, q: int) -> None:
    mps[q] = np.einsum("ij,ajb->aib", gate, mps[q])


def _mps_2q(mps: list, gate: np.ndarray, q: int, tol: float, max_bond: int) -> None:
    left, right = mps[q], mps[q + 1]
    theta = np.einsum("aib,bjc->aijc", left, right)
    theta = np.einsum("klij,aijc->aklc", gate.reshape(2, 2, 2, 2), theta)
    a, _, _, c = theta.shape
    U, S, Vh = np.linalg.svd(theta.reshape(a * 2, 2 * c), full_matrices=False)
    keep = max(1, int((S > tol * S[0]).sum()))
    if keep > max_bond:
        raise RuntimeError(f"MPS bond dimension {keep} exceeds max_bond={max_bond}")
    mps[q] = U[:, :keep].reshape(a, 2, keep)
    mps[q + 1] = (S[:keep, None] * Vh[:keep]).reshape(keep, 2, c)


def feature_mps(x: np.ndarray, tol: float = 1e-14, max_bond: int = 64) -> list:
    """Pre-theta MPS of the Fig. 2 feature map (exact up to ``tol``)."""
    n = len(x)
    mps = [np.array([1.0, 0.0], dtype=complex).reshape(1, 2, 1) for _ in range(n)]
    for q in range(n):
        _mps_1q(mps, ry(x[q]) @ H, q)
    for q in range(n - 1):
        _mps_2q(mps, CNOT, q, tol, max_bond)
    for q in range(n):
        _mps_1q(mps, rx(x[q]), q)
    for q in range(n - 1):
        _mps_2q(mps, CNOT, q, tol, max_bond)
    return mps


def mps_adjacent_rdms(
    X: np.ndarray, tol: float = 1e-14, max_bond: int = 64
) -> np.ndarray:
    """Pre-theta adjacent-pair reduced states from the MPS, shape (N, n-1, 4, 4)."""
    N, n = X.shape
    out = np.empty((N, n - 1, 4, 4), dtype=complex)
    for a in range(N):
        mps = feature_mps(X[a], tol, max_bond)
        left = [np.ones((1, 1), dtype=complex)]
        for A in mps:
            left.append(np.einsum("xy,xsb,ysc->bc", left[-1], A, A.conj()))
        right = [np.ones((1, 1), dtype=complex)]
        for A in reversed(mps):
            right.append(np.einsum("asb,csd,bd->ac", A, A.conj(), right[-1]))
        right = right[::-1]  # right[k] = environment of sites k..n-1
        norm = left[-1][0, 0].real
        for i in range(n - 1):
            rho = np.einsum(
                "xy,xsb,btc,yud,dve,ce->stuv",
                left[i],
                mps[i],
                mps[i + 1],
                mps[i].conj(),
                mps[i + 1].conj(),
                right[i + 2],
            )
            out[a, i] = rho.reshape(4, 4) / norm
    return out


# --------------------------------------------------------------------------- kernel


def _ry_torch(theta: torch.Tensor) -> torch.Tensor:
    c, s = torch.cos(theta / 2), torch.sin(theta / 2)
    return torch.stack([torch.stack([c, -s], -1), torch.stack([s, c], -1)], -2).to(
        torch.complex128
    )


def rotate_rdms(rdms: torch.Tensor, theta: torch.Tensor, pairs) -> torch.Tensor:
    """Apply the trainable RY(theta_i) x RY(theta_j) to every pair state (differentiable)."""
    rot = _ry_torch(theta)
    out = []
    for p, (i, j) in enumerate(pairs):
        U = torch.kron(rot[i], rot[j])
        out.append(U @ rdms[:, p] @ U.conj().T)
    return torch.stack(out, dim=1)


def projected_kernel(rdms_a: torch.Tensor, rdms_b: torch.Tensor) -> torch.Tensor:
    """(1/|P|) sum_p Tr[rho_p(a) rho_p(b)] for all pairs of points, shape (Na, Nb)."""
    P = rdms_a.shape[1]
    return torch.einsum("apij,bpji->ab", rdms_a, rdms_b).real / P


def pair_rdms(
    X: np.ndarray, pairs_mode: str, simulator: str
) -> tuple[np.ndarray, list]:
    """Pre-theta pair states for inputs X (N, n) with the chosen pair set and simulator."""
    n = X.shape[1]
    if pairs_mode == "adjacent":
        pairs = adjacent_pairs(n)
    elif pairs_mode == "all":
        pairs = all_pairs(n)
    else:
        raise ValueError(f"pairs must be 'adjacent' or 'all', got {pairs_mode!r}")
    if simulator == "statevector":
        return statevector_pair_rdms(X, pairs), pairs
    if simulator == "mps":
        if pairs_mode != "adjacent":
            raise ValueError("the MPS simulator computes adjacent pairs only")
        return mps_adjacent_rdms(X), pairs
    raise ValueError(f"simulator must be 'statevector' or 'mps', got {simulator!r}")
