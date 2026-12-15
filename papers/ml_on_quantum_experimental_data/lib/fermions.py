"""Free-fermion hopping model, Givens-circuit preparation and noisy measurement (S1).

Conventions
-----------
- Modes ``0 .. n-1`` map to qubits ``0 .. n-1`` (Jordan-Wigner, qubit ``p`` holds
  occupation ``n_p``). A computational-basis index uses qubit 0 as the most
  significant bit.
- ``C_ij = <a_i^dag a_j>``. Every state here is real, so ``C`` is real symmetric.
- A Slater determinant is described by ``orbitals`` (n_modes x n_particles) with
  orthonormal columns; then ``C = orbitals @ orbitals.T``.

Paper mapping: H_hop (Fig. 2a), Givens preparation (Fig. 2b, SI 3.5, Fig. S7),
parity measurement via recompiling (SI 3.5, SE15), particle-number post-selection
and McWeeny purification (SI 3.3-3.4, SE8).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

N_MODES = 12
N_PARTICLES = 6


# --------------------------------------------------------------------------- model
def hopping_matrix(couplings: np.ndarray) -> np.ndarray:
    """Single-particle matrix of H = sum_i x_i (a_i^dag a_{i+1} + h.c.), open chain.

    Parameters
    ----------
    couplings : numpy.ndarray
        Shape ``(n_modes - 1,)``.

    Returns
    -------
    numpy.ndarray
        Real symmetric ``(n_modes, n_modes)`` matrix.
    """
    couplings = np.asarray(couplings, dtype=float)
    n_modes = couplings.shape[0] + 1
    matrix = np.zeros((n_modes, n_modes))
    idx = np.arange(n_modes - 1)
    matrix[idx, idx + 1] = couplings
    matrix[idx + 1, idx] = couplings
    return matrix


def ground_state_orbitals(
    couplings: np.ndarray, n_particles: int = N_PARTICLES
) -> np.ndarray:
    """Occupied orbitals of the half-filled ground state (lowest ``n_particles`` levels)."""
    _, vectors = np.linalg.eigh(hopping_matrix(couplings))
    return vectors[:, :n_particles]


def exact_correlation_matrix(
    couplings: np.ndarray, n_particles: int = N_PARTICLES
) -> np.ndarray:
    """Exact-diagonalization target ``C = Q Q^T`` (the paper's ED test labels)."""
    orbitals = ground_state_orbitals(couplings, n_particles)
    return orbitals @ orbitals.T


def exact_correlation_batch(
    inputs: np.ndarray, n_particles: int = N_PARTICLES
) -> np.ndarray:
    """Vectorized :func:`exact_correlation_matrix` over a batch, shape ``(N, n, n)``."""
    inputs = np.asarray(inputs, dtype=float)
    n_points, n_bonds = inputs.shape
    n_modes = n_bonds + 1
    matrices = np.zeros((n_points, n_modes, n_modes))
    idx = np.arange(n_bonds)
    matrices[:, idx, idx + 1] = inputs
    matrices[:, idx + 1, idx] = inputs
    _, vectors = np.linalg.eigh(matrices)
    occupied = vectors[:, :, :n_particles]
    return occupied @ occupied.transpose(0, 2, 1)


def ssh_couplings(intra: float, inter: float, n_modes: int = N_MODES) -> np.ndarray:
    """SSH chain as a hopping input: x = (v, w, v, w, ..., v) (PAPER_ANALYSIS §2.3)."""
    return np.array([intra if i % 2 == 0 else inter for i in range(n_modes - 1)])


# ------------------------------------------------------------- Givens decomposition
@dataclass(frozen=True)
class GivensRotation:
    """Rotation of adjacent modes ``(mode, mode + 1)`` by angle ``theta``.

    As an ``n x n`` matrix it is the identity except the block
    ``[[cos, -sin], [sin, cos]]`` on rows/columns ``(mode, mode + 1)``.
    """

    mode: int
    theta: float

    def matrix(self, n_modes: int) -> np.ndarray:
        rotation = np.eye(n_modes)
        c, s = np.cos(self.theta), np.sin(self.theta)
        rotation[self.mode, self.mode] = c
        rotation[self.mode, self.mode + 1] = -s
        rotation[self.mode + 1, self.mode] = s
        rotation[self.mode + 1, self.mode + 1] = c
        return rotation


def givens_decomposition(orbitals: np.ndarray) -> list[GivensRotation]:
    """Decompose a real Slater determinant into ``M (N - M)`` adjacent Givens rotations.

    Follows the standard construction (Jiang et al. 2018; OpenFermion
    ``givens_decomposition``): with ``V = orbitals.T`` (M x N), left row rotations
    first zero the upper-right triangle ``V[i, j] = 0`` for ``j > N - M + i``; then
    column rotations zero ``V[i, j]`` for ``j = N - M + i`` down to ``i + 1``,
    moving weight left, until ``V R = [D 0]``. Orthonormality of the rows makes
    the finished rows exact unit vectors, so ``M (N - M)`` rotations suffice
    (36 for N = 12, M = 6, as in SI 5.1.3).

    Returns
    -------
    list of GivensRotation
        ``[G_1, ..., G_K]`` with ``R = G_1 G_2 ... G_K`` (as matrices). The state is
        ``U(R)|1^M 0^(N-M)> = U(G_1) ... U(G_K) |1^M 0^(N-M)>``, so a circuit
        applies ``G_K`` first and ``G_1`` last.
    """
    rows = np.array(orbitals, dtype=float).T.copy()
    n_particles, n_modes = rows.shape
    # Step A: row rotations (allowed: they only change the determinant's sign).
    for column in range(n_modes - 1, n_modes - n_particles, -1):
        for row in range(n_particles - n_modes + column):
            a, b = rows[row, column], rows[row + 1, column]
            if abs(a) < 1e-14:
                continue
            r = np.hypot(a, b)
            c, s = b / r, a / r
            upper, lower = rows[row].copy(), rows[row + 1].copy()
            rows[row] = c * upper - s * lower
            rows[row + 1] = s * upper + c * lower
    # Step B: column rotations on (j - 1, j) zeroing rows[i, j].
    rotations: list[GivensRotation] = []
    for i in range(n_particles):
        for j in range(n_modes - n_particles + i, i, -1):
            left, right = rows[i, j - 1], rows[i, j]
            # new column j = -sin * left + cos * right = 0  =>  tan(theta) = right / left
            rotation = GivensRotation(mode=j - 1, theta=float(np.arctan2(right, left)))
            rows = rows @ rotation.matrix(n_modes)
            rotations.append(rotation)
    return rotations


def givens_qubit_gate(theta: float) -> np.ndarray:
    """Two-qubit unitary of U(G(theta)) on adjacent modes, basis |n_p n_(p+1)>.

    ``U a_p^dag U^dag = cos a_p^dag + sin a_(p+1)^dag`` and
    ``U a_(p+1)^dag U^dag = -sin a_p^dag + cos a_(p+1)^dag`` (columns of the 2x2
    block). Adjacent modes carry no Jordan-Wigner string between them.
    """
    c, s = np.cos(theta), np.sin(theta)
    gate = np.zeros((4, 4))
    gate[0, 0] = 1.0  # |00>
    gate[0b11, 0b11] = 1.0  # |11>: determinant of the rotation
    # |10> = a_p^dag|00> -> c|10> + s|01>
    gate[0b10, 0b10] = c
    gate[0b01, 0b10] = s
    # |01> = a_(p+1)^dag|00> -> -s|10> + c|01>
    gate[0b10, 0b01] = -s
    gate[0b01, 0b01] = c
    return gate


# ------------------------------------------------------------- measurement circuits
def round_robin_matchings(n_modes: int) -> list[list[tuple[int, int]]]:
    """Partition all mode pairs into ``n_modes - 1`` perfect matchings (circle method)."""
    if n_modes % 2:
        raise ValueError("round-robin matchings need an even number of modes")
    players = list(range(n_modes))
    rounds = []
    for _ in range(n_modes - 1):
        rounds.append(
            [
                tuple(sorted((players[k], players[n_modes - 1 - k])))
                for k in range(n_modes // 2)
            ]
        )
        players = [players[0], players[-1], *players[1:-1]]
    return rounds


def pair_rotation(n_modes: int, pairs: list[tuple[int, int]]) -> np.ndarray:
    """Orthogonal basis change mixing each pair ``(i, j)`` into ``(i+j)/sqrt2, (i-j)/sqrt2``.

    Applying it to the orbitals and measuring occupations gives
    ``C_ij = (n_plus - n_minus) / 2`` with ``n_plus`` on mode ``i`` and ``n_minus``
    on mode ``j``: the paper's parity measurement recompiled into the Givens
    network (SI 3.5, SE14-SE15), generalised to non-adjacent pairs.
    """
    basis = np.eye(n_modes)
    for i, j in pairs:
        basis[[i, j]] = 0.0
        basis[i, i] = basis[i, j] = 1 / np.sqrt(2)
        basis[j, i] = 1 / np.sqrt(2)
        basis[j, j] = -1 / np.sqrt(2)
    return basis


def measurement_settings(n_modes: int = N_MODES) -> list[np.ndarray]:
    """Basis changes: identity (diagonal) plus one per round-robin matching."""
    return [np.eye(n_modes)] + [
        pair_rotation(n_modes, m) for m in round_robin_matchings(n_modes)
    ]


def correlation_from_occupations(
    occupations: list[np.ndarray], n_modes: int = N_MODES
) -> np.ndarray:
    """Assemble ``C`` from per-setting mean occupations (same order as settings)."""
    matrix = np.diag(occupations[0])
    for occ, pairs in zip(occupations[1:], round_robin_matchings(n_modes), strict=True):
        for i, j in pairs:
            value = 0.5 * (occ[i] - occ[j])
            matrix[i, j] = matrix[j, i] = value
    return matrix


# ------------------------------------------------------------ statevector simulator
_PAULIS = np.array(
    [[[1, 0], [0, 1]], [[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]],
    dtype=complex,
)


def _apply_one(state: np.ndarray, gate: np.ndarray, qubit: int) -> np.ndarray:
    state = np.tensordot(gate, state, axes=([1], [qubit]))
    return np.moveaxis(state, 0, qubit)


def _apply_two(state: np.ndarray, gate: np.ndarray, q0: int, q1: int) -> np.ndarray:
    gate = gate.reshape(2, 2, 2, 2)
    state = np.tensordot(gate, state, axes=([2, 3], [q0, q1]))
    return np.moveaxis(state, [0, 1], [q0, q1])


@dataclass(frozen=True)
class NoiseModel:
    """Pauli noise per gate, scaled by ``scale`` (LOG.md Synthetic Data Specification).

    ``p_single`` / ``p_two`` are depolarizing probabilities in the convention
    ``rho -> (1 - p) rho + p I/d``: a uniformly random Pauli (identity included)
    is applied with probability ``p``. ``p_readout`` flips each measured bit.
    """

    p_single: float = 2.262e-4
    p_two: float = 7.476e-3
    p_readout: float = 1.090e-2
    scale: float = 1.0

    @property
    def single(self) -> float:
        return min(1.0, self.p_single * self.scale)

    @property
    def two(self) -> float:
        return min(1.0, self.p_two * self.scale)

    @property
    def readout(self) -> float:
        return min(0.5, self.p_readout * self.scale)


# Each Givens block is 2 CNOT/ECR plus single-qubit R_Y layers (Fig. S7): we model
# two 2-qubit depolarizing events and two single-qubit events per qubit after the
# block (noise placed at block boundaries; LOG.md decision).
_TWO_QUBIT_EVENTS_PER_BLOCK = 2
_SINGLE_QUBIT_EVENTS_PER_BLOCK = 2


def _error_locations(rotations: list[GivensRotation], n_particles: int) -> list[tuple]:
    """List of (kind, qubits) noise locations in circuit order."""
    locations: list[tuple] = [("one", (q,)) for q in range(n_particles)]  # X prep gates
    for rotation in reversed(rotations):
        pair = (rotation.mode, rotation.mode + 1)
        locations += [("two", pair)] * _TWO_QUBIT_EVENTS_PER_BLOCK
        locations += [
            ("one", (pair[0],)),
            ("one", (pair[1],)),
        ] * _SINGLE_QUBIT_EVENTS_PER_BLOCK
    return locations


def _run_circuit(
    rotations: list[GivensRotation],
    n_modes: int,
    n_particles: int,
    errors: dict[int, tuple[int, ...]],
) -> np.ndarray:
    """Statevector of the preparation circuit with Pauli ``errors`` inserted.

    ``errors`` maps a location index (see :func:`_error_locations`) to Pauli
    labels (0..3 per qubit of that location).
    """
    state = np.zeros((2,) * n_modes, dtype=complex)
    state[(1,) * n_particles + (0,) * (n_modes - n_particles)] = 1.0
    location = 0
    for q in range(n_particles):
        if location in errors:
            state = _apply_one(state, _PAULIS[errors[location][0]], q)
        location += 1
    for rotation in reversed(rotations):
        p0, p1 = rotation.mode, rotation.mode + 1
        state = _apply_two(
            state, givens_qubit_gate(rotation.theta).astype(complex), p0, p1
        )
        n_block_locations = (
            _TWO_QUBIT_EVENTS_PER_BLOCK + 2 * _SINGLE_QUBIT_EVENTS_PER_BLOCK
        )
        for offset in range(n_block_locations):
            labels = errors.get(location + offset)
            if labels is None:
                continue
            if offset < _TWO_QUBIT_EVENTS_PER_BLOCK:
                state = _apply_two(
                    state, np.kron(_PAULIS[labels[0]], _PAULIS[labels[1]]), p0, p1
                )
            else:
                qubit = p0 if (offset - _TWO_QUBIT_EVENTS_PER_BLOCK) % 2 == 0 else p1
                state = _apply_one(state, _PAULIS[labels[0]], qubit)
        location += n_block_locations
    return state


def _sample_errors(
    locations: list[tuple], noise: NoiseModel, rng: np.random.Generator
) -> dict:
    """One Pauli-error trajectory conditioned on at least one nontrivial error."""
    while True:
        errors: dict[int, tuple[int, ...]] = {}
        for index, (kind, qubits) in enumerate(locations):
            prob = noise.two if kind == "two" else noise.single
            if rng.random() >= prob:
                continue
            labels = tuple(int(v) for v in rng.integers(0, 4, size=len(qubits)))
            if any(labels):
                errors[index] = labels
        if errors:
            return errors


def noisy_probabilities(
    orbitals: np.ndarray,
    noise: NoiseModel,
    rng: np.random.Generator,
    n_trajectories: int,
) -> np.ndarray:
    """Outcome distribution of the noisy preparation circuit (before readout error).

    The Pauli channel is a mixture over error trajectories. The error-free branch
    (weight ``w0``) is computed exactly; the rest is estimated from
    ``n_trajectories`` trajectories conditioned on at least one error.
    """
    n_modes, n_particles = orbitals.shape
    rotations = givens_decomposition(orbitals)
    locations = _error_locations(rotations, n_particles)
    probs_nontrivial = []
    for kind, qubits in locations:
        p = noise.two if kind == "two" else noise.single
        probs_nontrivial.append(p * (1 - 4.0 ** (-len(qubits))))
    weight_clean = float(np.prod(1 - np.asarray(probs_nontrivial)))
    clean = np.abs(_run_circuit(rotations, n_modes, n_particles, {})) ** 2
    if weight_clean > 1 - 1e-15 or n_trajectories == 0:
        return clean.reshape(-1)
    noisy = np.zeros_like(clean)
    for _ in range(n_trajectories):
        errors = _sample_errors(locations, noise, rng)
        noisy += np.abs(_run_circuit(rotations, n_modes, n_particles, errors)) ** 2
    mixture = weight_clean * clean + (1 - weight_clean) * noisy / n_trajectories
    return mixture.reshape(-1)


def _index_bits(n_modes: int) -> np.ndarray:
    indices = np.arange(2**n_modes)
    return ((indices[:, None] >> (n_modes - 1 - np.arange(n_modes))) & 1).astype(
        np.uint8
    )


def sample_bitstrings(
    probabilities: np.ndarray, shots: int, p_readout: float, rng: np.random.Generator
) -> np.ndarray:
    """Draw ``shots`` outcomes and apply independent readout bit flips; ``(shots, n)``."""
    n_modes = int(np.log2(probabilities.size))
    probabilities = np.clip(probabilities, 0, None)
    counts = rng.multinomial(shots, probabilities / probabilities.sum())
    bits = np.repeat(_index_bits(n_modes), counts, axis=0)
    flips = rng.random(bits.shape) < p_readout
    bits = bits ^ flips.astype(np.uint8)
    return bits[rng.permutation(len(bits))]


def mcweeny_purify(
    matrix: np.ndarray, tol: float = 1e-10, max_iter: int = 50
) -> np.ndarray:
    """McWeeny purification ``C <- C^2 (3I - 2C)`` (SE8) until idempotent."""
    current = 0.5 * (matrix + matrix.T)
    identity = np.eye(current.shape[0])
    for _ in range(max_iter):
        if np.linalg.norm(current @ current - current) < tol:
            break
        current = current @ current @ (3 * identity - 2 * current)
    if not np.all(np.isfinite(current)):
        raise FloatingPointError(
            "McWeeny purification diverged: input eigenvalues outside (-1/2, 3/2)"
        )
    return current


@dataclass
class MeasuredCorrelation:
    """Raw and mitigated correlation matrices of one data point."""

    raw: np.ndarray
    mitigated: np.ndarray
    postselection_rate: float


def measure_correlation(
    couplings: np.ndarray,
    noise: NoiseModel,
    shots: int,
    n_trajectories: int,
    rng: np.random.Generator,
    n_particles: int = N_PARTICLES,
) -> MeasuredCorrelation:
    """Simulate the paper's measurement of ``C`` for one hopping input.

    One circuit per measurement setting (identity + 11 matchings), each with
    ``shots`` shots. Raw: plain shot averages. Mitigated: particle-number
    post-selection on every setting, then McWeeny purification.
    """
    orbitals = ground_state_orbitals(couplings, n_particles)
    n_modes = orbitals.shape[0]
    raw_occ, post_occ, kept = [], [], []
    for basis in measurement_settings(n_modes):
        probs = noisy_probabilities(basis @ orbitals, noise, rng, n_trajectories)
        bits = sample_bitstrings(probs, shots, noise.readout, rng)
        raw_occ.append(bits.mean(axis=0))
        mask = bits.sum(axis=1) == n_particles
        kept.append(mask.mean())
        if not mask.any():
            raise RuntimeError("post-selection removed every shot; noise too strong")
        post_occ.append(bits[mask].mean(axis=0))
    raw = correlation_from_occupations(raw_occ, n_modes)
    mitigated = mcweeny_purify(correlation_from_occupations(post_occ, n_modes))
    return MeasuredCorrelation(
        raw=raw, mitigated=mitigated, postselection_rate=float(np.mean(kept))
    )


def correlation_rmse(predicted: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Per-point RMSE over all ``n x n`` entries (primary RMSE definition, LOG.md)."""
    diff = np.asarray(predicted) - np.asarray(target)
    return np.sqrt(np.mean(diff**2, axis=(-2, -1)))
