"""Interpretable Renyi-2 classifier on 9 qubits (S5; paper Fig. 5, SI 3.8, 5.4).

Reproduction choices:

- Topological fixed point = d = 3 rotated surface code |0_L>; trivial = |0>^9.
- Data points: fixed point, then 2 layers of (CX layer, Haar single-qubit gates),
  CX layers ``grid_neighbour_layers(3)[0]`` and ``[1]``.
- Paper qubit labels follow a snake numbering of the 3x3 grid (1 2 3 / 6 5 4 /
  7 8 9), so the measured block {1, 2, 5, 6} is the top-left 2x2 block:
  label 1 -> (0,0), 2 -> (0,1), 5 -> (1,1), 6 -> (1,0).
- Noise: local depolarizing on the measured qubits before measurement and
  readout flips (as in :mod:`lib.surface_code`), Pauli-basis tomography
  (3^4 bases x ``shots``), MLE reconstruction, optional MEM.
"""

from __future__ import annotations

import itertools

import numpy as np

from .shadows import PAULIS, haar_unitaries
from .spt import P1_BASE, P2_BASE, PM_BASE
from .surface_code import encoder_cx_count, grid_neighbour_layers, logical_zero

DISTANCE = 3
N_QUBITS = 9
# Paper labels -> grid index (row * 3 + col) under snake numbering.
LABEL_TO_QUBIT = {1: 0, 2: 1, 5: 4, 6: 3}
SUBSYSTEM_LABELS = (1, 2, 5, 6)
FEATURE_SUBSETS = [
    (1,), (2,), (5,), (6,),
    (1, 2), (1, 5), (1, 6), (2, 5), (2, 6), (5, 6),
    (1, 2, 5), (1, 2, 6), (1, 5, 6), (2, 5, 6),
    (1, 2, 5, 6),
]  # fmt: skip
# Paper SI 5.4.5 printed classifiers.
W_ML = np.array(
    [
        0.0780,
        0.0736,
        0.0232,
        0.0342,
        0.230,
        0.103,
        0.113,
        0.0786,
        0.0977,
        0.091,
        0.235,
        0.254,
        0.172,
        0.0152,
        0.171,
    ]
)
W0_ML = -2.23
W_TEE = np.array([1, 0, 0, 1, 0, 0, -1, 1, 0, 0, -1, 0, 0, -1, 1], dtype=float)
W0_TEE = 0.1
N_LAYERS = 2


# ------------------------------------------------------------------- states
def fixed_point(phase: str) -> np.ndarray:
    if phase == "topological":
        return logical_zero(DISTANCE, dtype=np.complex128).reshape(-1)
    if phase == "trivial":
        state = np.zeros(2**N_QUBITS, dtype=complex)
        state[0] = 1.0
        return state
    raise ValueError(f"unknown phase: {phase}")


def _apply_one_batch(states: np.ndarray, gates: np.ndarray, qubit: int) -> np.ndarray:
    """Apply per-sample single-qubit ``gates`` (B, 2, 2) to ``states`` (B, 2, ..., 2)."""
    moved = np.moveaxis(states, qubit + 1, -1)
    shape = moved.shape
    flat = moved.reshape(shape[0], -1, 2)
    flat = np.einsum("bij,bkj->bki", gates, flat)
    return np.moveaxis(flat.reshape(shape), -1, qubit + 1)


def _apply_cx_batch(states: np.ndarray, control: int, target: int) -> np.ndarray:
    states = states.copy()
    index = [slice(None)] * states.ndim
    index[control + 1] = 1
    sub = states[tuple(index)]
    target_axis = (target if target < control else target - 1) + 1
    states[tuple(index)] = np.flip(sub, axis=target_axis)
    return states


LAYER_ORDERS = ("single_first", "cx_first")


def random_states(
    phase: str, batch: int, rng: np.random.Generator, layer_order: str
) -> np.ndarray:
    """``batch`` data states of one phase, shape ``(batch, 512)``.

    Each of the ``N_LAYERS`` layers is one Haar single-qubit gate per qubit and
    one grid CX layer. The paper does not give the order within a layer
    (PAPER_ANALYSIS §6.12). ``"single_first"`` (primary, reproduction choice) applies
    the single-qubit gates before the CX gates; ``"cx_first"`` applies the CX gates
    directly to the fixed point, which partly disentangles |0_L> and makes the
    paper's printed classifier weights fail.
    """
    if layer_order not in LAYER_ORDERS:
        raise ValueError(
            f"layer_order must be one of {LAYER_ORDERS}, got {layer_order!r}"
        )
    states = np.broadcast_to(fixed_point(phase), (batch, 2**N_QUBITS)).copy()
    states = states.reshape((batch,) + (2,) * N_QUBITS)
    layers = grid_neighbour_layers(DISTANCE)

    def single_qubit_layer(states):
        gates = haar_unitaries(rng, (batch, N_QUBITS))
        for qubit in range(N_QUBITS):
            states = _apply_one_batch(states, gates[:, qubit], qubit)
        return states

    for layer in range(N_LAYERS):
        if layer_order == "single_first":
            states = single_qubit_layer(states)
        for control, target in layers[layer]:
            states = _apply_cx_batch(states, control, target)
        if layer_order == "cx_first":
            states = single_qubit_layer(states)
    return states.reshape(batch, -1)


# ----------------------------------------------------------- reduced states
def subsystem_rdm(states: np.ndarray) -> np.ndarray:
    """4-qubit RDM of the block in paper-label order (1, 2, 5, 6); shape (B, 16, 16)."""
    qubits = [LABEL_TO_QUBIT[label] for label in SUBSYSTEM_LABELS]
    rest = [q for q in range(N_QUBITS) if q not in qubits]
    tensor = states.reshape((states.shape[0],) + (2,) * N_QUBITS)
    tensor = np.transpose(tensor, [0] + [q + 1 for q in qubits] + [q + 1 for q in rest])
    tensor = tensor.reshape(states.shape[0], 16, -1)
    return np.einsum("bik,bjk->bij", tensor, tensor.conj())


def partial_rdm(rho: np.ndarray, keep: list[int]) -> np.ndarray:
    """Trace out all positions of the 4-qubit ``rho`` (B, 16, 16) except ``keep``."""
    n = 4
    tensor = rho.reshape((rho.shape[0],) + (2,) * (2 * n))
    traced = [p for p in range(n) if p not in keep]
    for offset, position in enumerate(sorted(traced, reverse=True)):
        tensor = np.trace(tensor, axis1=position + 1, axis2=position + 1 + (n - offset))
    dim = 2 ** len(keep)
    return tensor.reshape(rho.shape[0], dim, dim)


def renyi2_features(rho: np.ndarray) -> np.ndarray:
    """``S2(rho_A) = -log2 Tr(rho_A^2)`` for the 15 subsets (SE20 order); (B, 15)."""
    features = []
    for subset in FEATURE_SUBSETS:
        keep = [SUBSYSTEM_LABELS.index(label) for label in subset]
        sub = partial_rdm(rho, keep)
        purity = np.einsum("bij,bji->b", sub, sub).real
        features.append(-np.log2(np.clip(purity, 1e-15, None)))
    return np.stack(features, axis=1)


# --------------------------------------------------------- noisy tomography
def depolarize_local(rho: np.ndarray, probability: float) -> np.ndarray:
    """Local depolarizing (uniform random Pauli w.p. ``probability``) on each of 4 qubits."""
    out = rho
    for position in range(4):
        mixed = np.zeros_like(out)
        for pauli in PAULIS:
            op = np.kron(
                np.kron(np.eye(2**position), pauli), np.eye(2 ** (3 - position))
            )
            mixed = mixed + op @ out @ op.conj().T
        out = (1 - probability) * out + probability * mixed / 4
    return out


# Measurement basis change: rows map X, Y, Z eigenbases to Z.
_BASIS_CHANGE = np.array(
    [
        np.array([[1, 1], [1, -1]]) / np.sqrt(2),
        np.array([[1, -1j], [1, 1j]]) / np.sqrt(2),
        np.eye(2),
    ],
    dtype=complex,
)
BASES = list(itertools.product(range(3), repeat=4))


def basis_unitary(basis: tuple[int, ...]) -> np.ndarray:
    out = np.array([[1.0 + 0j]])
    for b in basis:
        out = np.kron(out, _BASIS_CHANGE[b])
    return out


def readout_response(p_readout: float) -> np.ndarray:
    """Exact 16x16 response matrix of independent symmetric bit flips."""
    single = np.array([[1 - p_readout, p_readout], [p_readout, 1 - p_readout]])
    out = np.array([[1.0]])
    for _ in range(4):
        out = np.kron(out, single)
    return out


def tomography_frequencies(
    rho: np.ndarray, shots: int, p_readout: float, rng: np.random.Generator
) -> np.ndarray:
    """Sampled outcome frequencies for every Pauli basis; shape (81, 16)."""
    response = readout_response(p_readout)
    out = np.empty((len(BASES), 16))
    for k, basis in enumerate(BASES):
        u = basis_unitary(basis)
        probs = np.clip(np.real(np.diag(u @ rho @ u.conj().T)), 0, None)
        probs = response @ (probs / probs.sum())
        out[k] = rng.multinomial(shots, probs / probs.sum()) / shots
    return out


def calibrate_response(
    p_readout: float, shots: int, rng: np.random.Generator
) -> np.ndarray:
    """MEM response matrix estimated from ``shots`` per computational basis state (SI 3.8)."""
    exact = readout_response(p_readout)
    estimate = np.empty_like(exact)
    for prepared in range(16):
        estimate[:, prepared] = rng.multinomial(shots, exact[:, prepared]) / shots
    return estimate


def apply_mem(frequencies: np.ndarray, response: np.ndarray) -> np.ndarray:
    """``p_MEM = R^-1 p_exp`` per basis, clipped to the simplex for MLE."""
    corrected = np.linalg.solve(response, frequencies.T).T
    corrected = np.clip(corrected, 0, None)
    return corrected / corrected.sum(axis=1, keepdims=True)


def mle_state(
    frequencies: np.ndarray, n_iter: int = 300, tol: float = 1e-10
) -> np.ndarray:
    """Maximum-likelihood state via the iterative R rho R algorithm (Hradil)."""
    projectors = []
    for basis in BASES:
        u = basis_unitary(basis)
        for outcome in range(16):
            vec = u.conj().T[:, outcome]
            projectors.append(np.outer(vec, vec.conj()))
    projectors = np.array(projectors)
    weights = frequencies.reshape(-1)
    rho = np.eye(16, dtype=complex) / 16
    for _ in range(n_iter):
        probs = np.einsum("kij,ji->k", projectors, rho).real
        ratio = np.where(probs > 1e-12, weights / np.clip(probs, 1e-12, None), 0.0)
        r_op = np.einsum("k,kij->ij", ratio, projectors)
        new = r_op @ rho @ r_op
        new /= np.trace(new).real
        if np.linalg.norm(new - rho) < tol:
            rho = new
            break
        rho = new
    return 0.5 * (rho + rho.conj().T)


# ------------------------------------------------------------------ noise model
def gate_counts(phase: str) -> tuple[float, float]:
    """(two-qubit, one-qubit) gates per qubit: preparation + 2 random layers + rotation."""
    layer_cx = sum(len(grid_neighbour_layers(DISTANCE)[k]) for k in range(N_LAYERS))
    random_two = 2 * layer_cx / N_QUBITS
    if phase == "topological":
        return 2 * encoder_cx_count(
            DISTANCE
        ) / N_QUBITS + random_two, 1.0 + N_LAYERS + 1.0
    return random_two, N_LAYERS + 1.0


def depolarizing_for(phase: str, scale: float) -> float:
    n_two, n_one = gate_counts(phase)
    return min(1.0, scale * (n_two * P2_BASE + n_one * P1_BASE))


def noisy_training_features(
    phase: str,
    n_states: int,
    scale: float,
    shots: int,
    response: np.ndarray | None,
    rng: np.random.Generator,
    layer_order: str,
) -> dict[str, np.ndarray]:
    """Raw and (if ``response``) MEM Renyi-2 features from simulated tomography."""
    states = random_states(phase, n_states, rng, layer_order)
    rhos = depolarize_local(subsystem_rdm(states), depolarizing_for(phase, scale))
    p_readout = min(0.5, scale * PM_BASE)
    raw, mem = [], []
    for rho in rhos:
        frequencies = tomography_frequencies(rho, shots, p_readout, rng)
        raw.append(mle_state(frequencies))
        if response is not None:
            mem.append(mle_state(apply_mem(frequencies, response)))
    out = {
        "raw": renyi2_features(np.array(raw)),
        "exact": renyi2_features(subsystem_rdm(states)),
    }
    if response is not None:
        out["mem"] = renyi2_features(np.array(mem))
    return out


def test_features(
    n_per_phase: int, noise_amplitude: float, rng: np.random.Generator, layer_order: str
) -> tuple:
    """Noiseless test states with additive ``U[-a, a]`` feature noise (D11)."""
    features, labels = [], []
    for label, phase in ((1, "topological"), (0, "trivial")):
        exact = renyi2_features(
            subsystem_rdm(random_states(phase, n_per_phase, rng, layer_order))
        )
        features.append(
            exact + rng.uniform(-noise_amplitude, noise_amplitude, exact.shape)
        )
        labels.append(np.full(n_per_phase, label))
    return np.concatenate(features), np.concatenate(labels)
