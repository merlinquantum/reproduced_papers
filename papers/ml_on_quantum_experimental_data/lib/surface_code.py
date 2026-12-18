"""Rotated surface code states and the topological vs trivial data (S4; paper Case 2-2).

Layout: data qubit ``(row, col)`` of a ``d x d`` grid has index ``row * d + col``.
Faces between data qubits alternate X / Z type by ``(row + col) % 2``; weight-2
boundary faces are X type on the top and bottom edges and Z type on the left
and right edges. This gives ``(d^2 - 1) / 2`` stabilizers of each type.

``|0_L> = prod_p (I + B_p) / sqrt2 |0>^n`` with ``B_p`` the X-type stabilizers
(paper Eq. 4, SE16). Measurement-assisted preparation with heavy-hex ancillas is
not simulated (deviation); its noise is replaced by the effective local
depolarizing model below.

Noise (reproduction choice): per-qubit pre-measurement depolarizing
``scale * (two_qubit_gates_per_qubit * p2 + one_qubit_gates_per_qubit * p1)`` and
readout flips ``scale * p_m``, as in :mod:`lib.spt`.
"""

from __future__ import annotations

import numpy as np
import quimb.tensor as qtn

from .mps import from_quimb
from .shadows import (
    PAULIS,
    MeasurementNoise,
    haar_unitaries,
    mps_shadow,
    right_canonical,
)
from .spt import P1_BASE, P2_BASE, PM_BASE

I2, X, _, Z = PAULIS


# ---------------------------------------------------------------------- layout
def stabilizers(distance: int) -> dict[str, list[tuple[int, ...]]]:
    """X- and Z-type stabilizer supports of the rotated code of ``distance``."""
    d = distance

    def idx(r: int, c: int) -> int:
        return r * d + c

    x_type, z_type = [], []
    for r in range(-1, d):
        for c in range(-1, d):
            cells = [
                (rr, cc)
                for rr in (r, r + 1)
                for cc in (c, c + 1)
                if 0 <= rr < d and 0 <= cc < d
            ]
            kind = "X" if (r + c) % 2 == 0 else "Z"
            if len(cells) == 4:
                (x_type if kind == "X" else z_type).append(
                    tuple(idx(*p) for p in cells)
                )
            elif len(cells) == 2:
                horizontal_edge = r in (-1, d - 1)
                if kind == "X" and horizontal_edge:
                    x_type.append(tuple(idx(*p) for p in cells))
                elif kind == "Z" and not horizontal_edge:
                    z_type.append(tuple(idx(*p) for p in cells))
    return {"X": x_type, "Z": z_type}


def grid_neighbour_layers(distance: int) -> list[list[tuple[int, int]]]:
    """Four disjoint nearest-neighbour pair sets: horizontal even/odd, vertical even/odd."""
    d = distance
    layers = []
    for offset in (0, 1):
        layers.append(
            [
                (r * d + c, r * d + c + 1)
                for r in range(d)
                for c in range(offset, d - 1, 2)
            ]
        )
    for offset in (0, 1):
        layers.append(
            [
                (r * d + c, (r + 1) * d + c)
                for r in range(offset, d - 1, 2)
                for c in range(d)
            ]
        )
    return layers


def encoder_cx_count(distance: int) -> int:
    """CX count of a standard |0_L> encoder: ``sum_p (|B_p| - 1)`` over X stabilizers."""
    return sum(len(p) - 1 for p in stabilizers(distance)["X"])


# ------------------------------------------------------------------ statevectors
def _flip(state: np.ndarray, qubits: tuple[int, ...]) -> np.ndarray:
    return np.flip(state, axis=qubits)


def logical_zero(distance: int, dtype=np.complex64) -> np.ndarray:
    """Noiseless ``|0_L>`` as an ``(2,) * n`` tensor."""
    n_qubits = distance**2
    state = np.zeros((2,) * n_qubits, dtype=dtype)
    state[(0,) * n_qubits] = 1.0
    for support in stabilizers(distance)["X"]:
        state = (state + _flip(state, support)) / np.sqrt(2)
    return state / np.linalg.norm(state)


def apply_one(state: np.ndarray, gate: np.ndarray, qubit: int) -> np.ndarray:
    state = np.tensordot(gate.astype(state.dtype), state, axes=([1], [qubit]))
    return np.moveaxis(state, 0, qubit)


def apply_cx(state: np.ndarray, control: int, target: int) -> np.ndarray:
    """CX by swapping the target's 0/1 slices where the control is 1."""
    state = state.copy()
    index_one = [slice(None)] * state.ndim
    index_one[control] = 1
    sub = state[tuple(index_one)]
    target_axis = target if target < control else target - 1
    state[tuple(index_one)] = np.flip(sub, axis=target_axis)
    return state


def product_state(unitaries: np.ndarray, dtype=np.complex64) -> np.ndarray:
    """``prod_i U_i |0>`` as an ``(2,) * n`` tensor."""
    state = np.array([1.0 + 0j], dtype=dtype)
    for u in unitaries:
        state = np.multiply.outer(state, u[:, 0].astype(dtype))
    return state.reshape((2,) * len(unitaries))


def trivial_state(
    distance: int, depth: int, rng: np.random.Generator, dtype=np.complex64
) -> np.ndarray:
    """Random product state then ``depth`` layers of (CX layer, Haar single-qubit gates).

    Layer ``k`` uses the CX pairs ``grid_neighbour_layers[k % 4]`` (reproduction choice).
    """
    n_qubits = distance**2
    state = product_state(haar_unitaries(rng, (n_qubits,)), dtype)
    layers = grid_neighbour_layers(distance)
    for layer in range(depth):
        for control, target in layers[layer % 4]:
            state = apply_cx(state, control, target)
        for qubit, gate in enumerate(haar_unitaries(rng, (n_qubits,))):
            state = apply_one(state, gate, qubit)
    return state


def control_state(
    distance: int, rng: np.random.Generator, dtype=np.complex64
) -> np.ndarray:
    """Non-topological control (E9; reproduction choice).

    Random product state, then as many CX gates as the |0_L> encoder on random
    nearest-neighbour grid pairs with random orientation, so the gate count
    matches but the plaquette structure is absent.
    """
    n_qubits = distance**2
    state = product_state(haar_unitaries(rng, (n_qubits,)), dtype)
    pairs = [pair for layer in grid_neighbour_layers(distance) for pair in layer]
    for _ in range(encoder_cx_count(distance)):
        control, target = pairs[rng.integers(len(pairs))]
        if rng.random() < 0.5:
            control, target = target, control
        state = apply_cx(state, control, target)
    return state


# ----------------------------------------------------------------- MPS builders
def statevector_to_mps(state: np.ndarray, cutoff: float = 1e-12) -> list[np.ndarray]:
    """Exact MPS of a statevector by successive SVDs (singular values below
    ``cutoff`` times the largest are dropped)."""
    n_qubits = state.ndim if state.ndim > 1 else int(np.log2(state.size))
    remainder = np.asarray(state, dtype=complex).reshape(1, -1)
    tensors = []
    for _ in range(n_qubits - 1):
        left_dim = remainder.shape[0]
        matrix = remainder.reshape(left_dim * 2, -1)
        u, s, vh = np.linalg.svd(matrix, full_matrices=False)
        keep = max(1, int(np.sum(s > cutoff * s[0])))
        tensors.append(u[:, :keep].reshape(left_dim, 2, keep))
        remainder = s[:keep, None] * vh[:keep]
    tensors.append(remainder.reshape(remainder.shape[0], 2, 1))
    return right_canonical(tensors)


def _circuit_with_product_state(n_qubits: int, rng: np.random.Generator):
    circuit = qtn.CircuitMPS(n_qubits, max_bond=None, cutoff=1e-12)
    for qubit, gate in enumerate(haar_unitaries(rng, (n_qubits,))):
        circuit.apply_gate_raw(gate, (qubit,))
    return circuit


def trivial_state_mps(
    distance: int, depth: int, rng: np.random.Generator
) -> list[np.ndarray]:
    """MPS of :func:`trivial_state` (same circuit, exact, row-major site order)."""
    n_qubits = distance**2
    circuit = _circuit_with_product_state(n_qubits, rng)
    layers = grid_neighbour_layers(distance)
    for layer in range(depth):
        for control, target in layers[layer % 4]:
            circuit.apply_gate("CX", control, target)
        for qubit, gate in enumerate(haar_unitaries(rng, (n_qubits,))):
            circuit.apply_gate_raw(gate, (qubit,))
    return right_canonical(from_quimb(circuit.psi))


def control_state_mps(distance: int, rng: np.random.Generator) -> list[np.ndarray]:
    """MPS of :func:`control_state` (same random construction)."""
    n_qubits = distance**2
    circuit = _circuit_with_product_state(n_qubits, rng)
    pairs = [pair for layer in grid_neighbour_layers(distance) for pair in layer]
    for _ in range(encoder_cx_count(distance)):
        control, target = pairs[rng.integers(len(pairs))]
        if rng.random() < 0.5:
            control, target = target, control
        circuit.apply_gate("CX", control, target)
    return right_canonical(from_quimb(circuit.psi))


# ------------------------------------------------------------------------ noise
def cx_per_qubit(distance: int, n_cx: int) -> float:
    return 2 * n_cx / distance**2


def gate_counts(kind: str, distance: int, depth: int = 0) -> tuple[float, float]:
    """(two-qubit, one-qubit) gates per qubit, measurement rotation included."""
    encoder = cx_per_qubit(distance, encoder_cx_count(distance))
    if kind in ("topological", "control"):
        return encoder, 2.0
    if kind == "trivial":
        per_layer = np.mean([len(layer) for layer in grid_neighbour_layers(distance)])
        return cx_per_qubit(distance, per_layer) * depth, 2.0 + depth
    raise ValueError(f"unknown kind: {kind}")


def measurement_noise(
    kind: str, distance: int, scale: float, depth: int = 0
) -> MeasurementNoise:
    n_two, n_one = gate_counts(kind, distance, depth)
    return MeasurementNoise(
        depolarizing=min(1.0, scale * (n_two * P2_BASE + n_one * P1_BASE)),
        readout=min(0.5, scale * PM_BASE),
    )


def raw_stabilizer_mean(distance: int, scale: float) -> float:
    """Mean raw stabilizer of noisy |0_L> (calibration target 0.733, SI 5.3.2)."""
    noise = measurement_noise("topological", distance, scale)
    factor = (1 - noise.depolarizing) * (1 - 2 * noise.readout)
    supports = stabilizers(distance)["X"] + stabilizers(distance)["Z"]
    return float(np.mean([factor ** len(s) for s in supports]))


def stabilizer_expectation(
    state: np.ndarray, support: tuple[int, ...], kind: str
) -> float:
    """Noiseless ``<psi| P_support |psi>`` for an all-X or all-Z stabilizer."""
    if kind == "X":
        other = _flip(state, support)
    else:
        other = state.copy()
        for q in support:
            index = [slice(None)] * state.ndim
            index[q] = 1
            other[tuple(index)] *= -1
    return float(np.real(np.vdot(state.reshape(-1), other.reshape(-1))))


# ------------------------------------------------------------------- S4 data set
def generate_topological_dataset(
    distance: int,
    depths: list[int],
    n_per_phase: int,
    n_snapshots: int,
    scale: float,
    rng: np.random.Generator,
    log=None,
) -> dict[str, np.ndarray]:
    """Shadows for topological, control and trivial (per depth) states.

    Topological and control data get a Haar product unitary applied virtually
    (SI 3.7): the recorded unitaries are ``U V^dag``.
    """
    from .shadows import apply_virtual_gates

    n_qubits = distance**2
    out: dict[str, np.ndarray] = {}

    def shadows_of(make_state, noise, virtual: bool):
        bits, unitaries = [], []
        for index in range(n_per_phase):
            b, u = mps_shadow(make_state(), n_snapshots, noise, rng)
            if virtual:
                u = apply_virtual_gates(u, haar_unitaries(rng, (n_qubits,)))
            bits.append(b)
            unitaries.append(u)
            if log is not None:
                log(index + 1)
        return np.stack(bits), np.stack(unitaries)

    zero_logical = statevector_to_mps(logical_zero(distance, dtype=np.complex128))
    out["topological_bits"], out["topological_unitaries"] = shadows_of(
        lambda: zero_logical,
        measurement_noise("topological", distance, scale),
        virtual=True,
    )
    out["control_bits"], out["control_unitaries"] = shadows_of(
        lambda: control_state_mps(distance, rng),
        measurement_noise("control", distance, scale),
        virtual=True,
    )
    for depth in depths:
        out[f"trivial_d{depth}_bits"], out[f"trivial_d{depth}_unitaries"] = shadows_of(
            lambda depth=depth: trivial_state_mps(distance, depth, rng),
            measurement_noise("trivial", distance, scale, depth),
            virtual=False,
        )
    return out
