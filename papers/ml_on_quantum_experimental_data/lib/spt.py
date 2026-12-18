"""44-qubit SPT vs trivial data on a periodic ring (S2; paper Case 2-1, SI 5.2).

States: fixed point (cluster state |C> or |+>^n), then two brick-wall layers of
symmetric two-qubit gates ``exp(i theta P)`` (SI 5.2.3, Fig. 3b). Layer 1 acts on
pairs ``(2k, 2k+1)``, layer 2 on ``(2k+1, 2k+2 mod n)`` (reproduction choice).

Noise (reproduction choice): effective local depolarizing before measurement, with
per-qubit probability ``scale * (n_two_qubit_gates * p2 + n_one_qubit_gates * p1)``
counted on that qubit's circuit, plus readout flips ``scale * p_m``. The cluster
circuit has two more CZ per qubit than the trivial one, as on hardware.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import quimb.tensor as qtn

from .mps import (
    from_quimb,
    left_environments,
    operator_expectation,
    right_canonical_expectation,
)
from .shadows import PAULIS, MeasurementNoise, mps_shadow, right_canonical

I2, X, Y, Z = PAULIS
P2_BASE, P1_BASE, PM_BASE = 7.476e-3, 2.262e-4, 1.090e-2

# Pauli sets for exp(i theta P) on a pair (SI 5.2.3); tuples are (first, second).
GATE_SETS = {
    "z2z2": [(I2, I2), (X, I2), (I2, X), (X, X)],
    "trs": [(I2, I2), (Z, I2), (I2, Z), (Z, Y), (Y, Z), (Z, X), (X, Z)],
}
SYMMETRY_CASES = ("z2z2", "trs", "none")
# Gate families for the unconstrained ("none") case. "haar" is the primary choice;
# "pauli_rotation" is the paper's exp(i theta P) form over all 16 two-qubit Paulis
# (C4 sensitivity check, fixed 2026-12-15).
NONE_GATE_SETS = ("haar", "pauli_rotation")
ALL_TWO_QUBIT_PAULIS = [(a, b) for a in PAULIS for b in PAULIS]

# Gate counts per qubit (two-qubit, one-qubit), including the measurement rotation.
GATES_PER_QUBIT = {
    "spt": (4, 2),  # 2 CZ + 2 LU layers; H + measurement rotation
    "trivial": (2, 2),  # 2 LU layers; H + measurement rotation
    "spt_fixed_point": (2, 2),  # 2 CZ; H + measurement rotation (E14 verification)
}


def depolarizing_for(circuit: str, scale: float) -> float:
    n_two, n_one = GATES_PER_QUBIT[circuit]
    return min(1.0, scale * (n_two * P2_BASE + n_one * P1_BASE))


def measurement_noise(circuit: str, scale: float) -> MeasurementNoise:
    return MeasurementNoise(
        depolarizing=depolarizing_for(circuit, scale), readout=min(0.5, scale * PM_BASE)
    )


def raw_cluster_stabilizer(scale: float) -> float:
    """Mean raw <Z X Z> on the noisy cluster fixed point (calibration target 0.876).

    A uniform random Pauli with probability ``f`` multiplies a non-identity Pauli
    expectation by ``1 - f``; readout flips multiply each measured factor by
    ``1 - 2 p_m``. The noiseless stabilizer is +1.
    """
    noise = measurement_noise("spt_fixed_point", scale)
    return ((1 - noise.depolarizing) * (1 - 2 * noise.readout)) ** 3


def symmetric_gate(
    case: str, rng: np.random.Generator, none_gate_set: str = "haar"
) -> np.ndarray:
    """One random two-qubit gate of the given symmetry class.

    Parameters
    ----------
    case : str
        One of ``SYMMETRY_CASES``.
    rng : numpy.random.Generator
        Source of the gate's randomness.
    none_gate_set : str
        Gate family for ``case == "none"``, one of ``NONE_GATE_SETS``. Ignored
        for the symmetric cases. Default value is ``"haar"``.

    Returns
    -------
    numpy.ndarray
        The 4x4 unitary.
    """
    if case == "none":
        if none_gate_set == "haar":
            # No symmetry constraint (reproduction choice): Haar SU(4)-like via QR.
            ginibre = rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4))
            q, r = np.linalg.qr(ginibre)
            return q * (np.diagonal(r) / np.abs(np.diagonal(r)))
        if none_gate_set != "pauli_rotation":
            raise ValueError(f"unknown none_gate_set {none_gate_set!r}")
        pauli_set = ALL_TWO_QUBIT_PAULIS
    else:
        pauli_set = GATE_SETS[case]
    first, second = pauli_set[rng.integers(len(pauli_set))]
    theta = rng.uniform(0, 2 * np.pi)
    pauli = np.kron(first, second)
    return np.cos(theta) * np.eye(4) + 1j * np.sin(theta) * pauli


@dataclass
class SPTState:
    """Right-canonical MPS of one data point and its phase label (1 = SPT)."""

    tensors: list[np.ndarray]
    label: int


def build_state(
    phase: str,
    case: str,
    n_qubits: int,
    rng: np.random.Generator,
    none_gate_set: str = "haar",
) -> SPTState:
    """Fixed point + two symmetric brick-wall layers as an MPS (exact at this depth)."""
    circuit = qtn.CircuitMPS(n_qubits, max_bond=None, cutoff=1e-12)
    for q in range(n_qubits):
        circuit.apply_gate("H", q)
    if phase == "spt":
        for start in (0, 1):
            for q in range(start, n_qubits, 2):
                circuit.apply_gate("CZ", q, (q + 1) % n_qubits)
    elif phase != "trivial":
        raise ValueError(f"unknown phase: {phase}")
    for start in (0, 1):
        for q in range(start, n_qubits, 2):
            circuit.apply_gate(
                symmetric_gate(case, rng, none_gate_set), q, (q + 1) % n_qubits
            )
    tensors = right_canonical(from_quimb(circuit.psi))
    return SPTState(tensors=tensors, label=int(phase == "spt"))


def generate_case(
    case: str,
    n_qubits: int,
    n_per_phase: int,
    n_snapshots: int,
    scale: float,
    rng: np.random.Generator,
    noise_mode: str = "phase",
    none_gate_set: str = "haar",
) -> dict[str, np.ndarray]:
    """Shadows for ``n_per_phase`` SPT and trivial states (labels balanced).

    ``noise_mode="phase"`` (primary) gives each phase the noise of its own circuit
    depth; ``"equal"`` gives both phases the SPT-circuit noise (E6 ablation that
    removes noise strength as a label-correlated feature). ``none_gate_set``
    selects the gate family of the ``"none"`` case (see ``symmetric_gate``).

    Returns arrays ``bits`` (S, T, n) uint8, ``unitaries`` (S, T, n, 2, 2),
    ``labels`` (S,), with SPT states first then trivial states, and
    ``string_order`` (S, n_lengths, n) with the exact noisy ``<S_ab>`` for every
    odd length in ``SOP_LENGTHS`` and every start site (E5, SOP baseline).
    """
    lengths = sop_lengths(n_qubits)
    bits, unitaries, labels, sops = [], [], [], []
    for phase in ("spt", "trivial"):
        noise_phase = phase if noise_mode == "phase" else "spt"
        if noise_mode not in ("phase", "equal"):
            raise ValueError(f"unknown noise_mode {noise_mode!r}")
        noise = measurement_noise(noise_phase, scale)
        for _ in range(n_per_phase):
            state = build_state(phase, case, n_qubits, rng, none_gate_set)
            b, u = mps_shadow(state.tensors, n_snapshots, noise, rng)
            bits.append(b)
            unitaries.append(u)
            labels.append(state.label)
            sops.append(noisy_string_order_profile(state, lengths, scale, noise_phase))
    return {
        "bits": np.stack(bits),
        "unitaries": np.stack(unitaries),
        "labels": np.array(labels, dtype=np.int64),
        "string_order": np.array(sops),
        "sop_lengths": np.array(lengths),
    }


def sop_lengths(n_qubits: int) -> list[int]:
    """Odd string lengths 3, 5, ..., n - 1 (Fig. 3c: 3..43 for n = 44)."""
    return list(range(3, n_qubits, 2))


def string_order_operators(
    start: int, length: int, n_qubits: int
) -> dict[int, np.ndarray]:
    """``S_ab = Z_a X_(a+1) X_(a+3) ... X_(b-1) Z_b`` spanning ``length`` sites.

    ``length`` counts sites (``b = a + length - 1``), so ``length = 3`` is the
    cluster stabilizer ``Z X Z`` and Fig. 3c's lengths 3..43 are odd. It equals the
    product of stabilizers ``K_(a+1) K_(a+3) ... K_(b-1)``, so it is +1 on |C>.
    """
    if length % 2 == 0 or length < 3:
        raise ValueError("string order parameter needs an odd length >= 3")
    ops = {start % n_qubits: Z, (start + length - 1) % n_qubits: Z}
    for offset in range(1, length - 1, 2):
        ops[(start + offset) % n_qubits] = X
    return ops


def noisy_string_order(
    state: SPTState, start: int, length: int, scale: float, phase: str
) -> float:
    """Exact noisy <S_ab>: noiseless MPS value times per-site depolarizing and readout factors."""
    n_qubits = len(state.tensors)
    ops = string_order_operators(start, length, n_qubits)
    noise = measurement_noise(phase, scale)
    damping = ((1 - noise.depolarizing) * (1 - 2 * noise.readout)) ** len(ops)
    return float(operator_expectation(state.tensors, ops).real * damping)


def noisy_string_order_profile(
    state: SPTState, lengths: list[int], scale: float, phase: str
) -> np.ndarray:
    """Noisy ``<S_ab>`` for every length in ``lengths`` and every start site, shape (n_lengths, n).

    Same values as :func:`noisy_string_order`, computed with cached left
    environments on the right-canonical MPS (needed for bond dimension 64 in the
    no-symmetry case, where the full-chain contraction takes ~1 s per string).
    """
    n_qubits = len(state.tensors)
    noise = measurement_noise(phase, scale)
    site_factor = (1 - noise.depolarizing) * (1 - 2 * noise.readout)
    envs = left_environments(state.tensors)
    profile = np.empty((len(lengths), n_qubits))
    for li, length in enumerate(lengths):
        for start in range(n_qubits):
            ops = string_order_operators(start, length, n_qubits)
            value = right_canonical_expectation(state.tensors, envs, ops).real
            profile[li, start] = value * site_factor ** len(ops)
    return profile
