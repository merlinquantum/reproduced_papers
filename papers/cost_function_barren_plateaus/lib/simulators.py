"""Exact pure-state simulators with one interface: dense statevector and MPS.

Conventions shared by both backends
-----------------------------------
- Qubit ``q`` is site / tensor axis ``q``; qubit 0 is the top wire in the
  paper's circuit figures (the kept qubit A of the autoencoder, Fig. 4).
- Basis state ``|b_0 b_1 ... b_{n-1}>`` with ``b_q`` the value of qubit ``q``.
- Two-qubit gates act only on nearest neighbours ``(q, q + 1)``; a 4x4 gate
  matrix is indexed ``|b_q b_{q+1}>`` (qubit ``q`` is the most significant bit).

Every circuit simulated in this reproduction (Haar-block alternating layered
ansatz with m = 2, RY-CZ autoencoder ansatz) uses only nearest-neighbour
gates, so the MPS backend is exact up to the singular-value cutoff, which only
discards numerically-zero Schmidt values.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

# Relative singular-value cutoff for the MPS. Exact Schmidt ranks of the
# circuits used here are small; values below this are floating-point noise.
MPS_RELATIVE_CUTOFF = 1e-13


def _validate_bits(bits: Sequence[int]) -> np.ndarray:
    array = np.asarray(bits, dtype=np.int64)
    if array.ndim != 1 or array.size == 0:
        raise ValueError("bits must be a non-empty 1D sequence")
    if np.any((array != 0) & (array != 1)):
        raise ValueError(f"bits must contain only 0/1, got {bits}")
    return array


class StatevectorSimulator:
    """Dense statevector with tensor shape ``(2,) * n``.

    Parameters
    ----------
    bits : Sequence[int]
        Computational basis input state, one bit per qubit.
    dtype : numpy dtype
        ``np.float64`` for real circuits (RY, CZ) or ``np.complex128``.
    """

    def __init__(self, bits: Sequence[int], dtype=np.complex128) -> None:
        bit_array = _validate_bits(bits)
        self.n_qubits = int(bit_array.size)
        self.dtype = np.dtype(dtype)
        self.state = np.zeros((2,) * self.n_qubits, dtype=self.dtype)
        self.state[tuple(bit_array)] = 1.0

    def copy(self) -> StatevectorSimulator:
        """Return an independent copy of the simulator state."""
        clone = object.__new__(StatevectorSimulator)
        clone.n_qubits = self.n_qubits
        clone.dtype = self.dtype
        clone.state = self.state.copy()
        return clone

    def apply_single(self, gate: np.ndarray, qubit: int) -> None:
        """Apply a 2x2 gate to ``qubit``."""
        updated = np.tensordot(gate, self.state, axes=([1], [qubit]))
        self.state = np.moveaxis(updated, 0, qubit)

    def apply_two(self, gate: np.ndarray, qubit: int) -> None:
        """Apply a 4x4 gate to the neighbouring pair ``(qubit, qubit + 1)``."""
        if not 0 <= qubit < self.n_qubits - 1:
            raise ValueError(f"two-qubit gate on ({qubit}, {qubit + 1}) out of range")
        gate_tensor = np.asarray(gate).reshape(2, 2, 2, 2)
        updated = np.tensordot(
            gate_tensor, self.state, axes=([2, 3], [qubit, qubit + 1])
        )
        self.state = np.moveaxis(updated, [0, 1], [qubit, qubit + 1])

    def zero_amplitude(self) -> complex:
        """Return ``<0...0|psi>``."""
        return complex(self.state[(0,) * self.n_qubits])

    def zero_probabilities(self) -> np.ndarray:
        """Return ``P(q_j = 0)`` for every qubit ``j`` (shape ``(n,)``)."""
        probabilities = np.abs(self.state) ** 2
        result = np.empty(self.n_qubits)
        for qubit in range(self.n_qubits):
            other_axes = tuple(axis for axis in range(self.n_qubits) if axis != qubit)
            result[qubit] = probabilities.sum(axis=other_axes)[0]
        return result

    def zero_count_distribution(self, counted_qubits: Sequence[int]) -> np.ndarray:
        """Distribution of the number of ``counted_qubits`` measured in ``|0>``.

        Returns
        -------
        numpy.ndarray
            Shape ``(len(counted_qubits) + 1,)``; entry ``z`` is
            ``P(exactly z of the counted qubits read 0)``. Uncounted qubits are
            traced out.
        """
        counted = list(counted_qubits)
        zero_count = np.zeros((2,) * self.n_qubits, dtype=np.int64)
        for qubit in counted:
            shape = [1] * self.n_qubits
            shape[qubit] = 2
            zero_count = zero_count + np.array([1, 0]).reshape(shape)
        probabilities = np.abs(self.state) ** 2
        return np.bincount(
            zero_count.ravel(),
            weights=probabilities.ravel(),
            minlength=len(counted) + 1,
        )


class MPSSimulator:
    """Open-boundary matrix product state, site tensors shaped ``(chi_l, 2, chi_r)``.

    Parameters
    ----------
    bits : Sequence[int]
        Computational basis input state (product state, bond dimension 1).
    dtype : numpy dtype
        ``np.float64`` for real circuits or ``np.complex128``.
    """

    def __init__(self, bits: Sequence[int], dtype=np.complex128) -> None:
        bit_array = _validate_bits(bits)
        self.n_qubits = int(bit_array.size)
        self.dtype = np.dtype(dtype)
        self.tensors: list[np.ndarray] = []
        for bit in bit_array:
            site = np.zeros((1, 2, 1), dtype=self.dtype)
            site[0, bit, 0] = 1.0
            self.tensors.append(site)

    def copy(self) -> MPSSimulator:
        """Return an independent copy of the MPS."""
        clone = object.__new__(MPSSimulator)
        clone.n_qubits = self.n_qubits
        clone.dtype = self.dtype
        clone.tensors = [tensor.copy() for tensor in self.tensors]
        return clone

    @property
    def max_bond_dimension(self) -> int:
        """Largest bond dimension currently stored."""
        return max(tensor.shape[2] for tensor in self.tensors)

    def apply_single(self, gate: np.ndarray, qubit: int) -> None:
        """Apply a 2x2 gate to ``qubit``."""
        self.tensors[qubit] = np.einsum("ab,lbr->lar", gate, self.tensors[qubit])

    def apply_two(self, gate: np.ndarray, qubit: int) -> None:
        """Apply a 4x4 gate to ``(qubit, qubit + 1)`` and re-split by SVD."""
        if not 0 <= qubit < self.n_qubits - 1:
            raise ValueError(f"two-qubit gate on ({qubit}, {qubit + 1}) out of range")
        left, right = self.tensors[qubit], self.tensors[qubit + 1]
        chi_left, chi_right = left.shape[0], right.shape[2]
        theta = np.einsum("lar,rbs->labs", left, right)
        theta = np.einsum(
            "abcd,lcds->labs", np.asarray(gate).reshape(2, 2, 2, 2), theta
        )
        matrix = theta.reshape(chi_left * 2, 2 * chi_right)
        u, singular_values, vh = np.linalg.svd(matrix, full_matrices=False)
        keep = singular_values > MPS_RELATIVE_CUTOFF * singular_values[0]
        rank = max(1, int(np.count_nonzero(keep)))
        u = u[:, :rank]
        right_factor = singular_values[:rank, None] * vh[:rank, :]
        self.tensors[qubit] = u.reshape(chi_left, 2, rank).astype(
            self.dtype, copy=False
        )
        self.tensors[qubit + 1] = right_factor.reshape(rank, 2, chi_right).astype(
            self.dtype, copy=False
        )

    def zero_amplitude(self) -> complex:
        """Return ``<0...0|psi>`` as a product of the ``|0>`` slices."""
        vector = np.ones((1,), dtype=self.dtype)
        for tensor in self.tensors:
            vector = vector @ tensor[:, 0, :]
        return complex(vector[0])

    def _right_environments(self) -> list[np.ndarray]:
        """``R[k]`` contracts sites ``k..n-1`` with their conjugates (shape chi x chi)."""
        environments = [np.ones((1, 1), dtype=self.dtype)]
        for tensor in reversed(self.tensors):
            env = environments[-1]
            environments.append(np.einsum("asc,bsd,cd->ab", tensor.conj(), tensor, env))
        environments.reverse()
        return environments

    def zero_probabilities(self) -> np.ndarray:
        """Return ``P(q_j = 0)`` for every qubit ``j`` (shape ``(n,)``)."""
        right = self._right_environments()
        left = np.ones((1, 1), dtype=self.dtype)
        norm = np.real(right[0][0, 0])
        result = np.empty(self.n_qubits)
        for site, tensor in enumerate(self.tensors):
            zero_slice = tensor[:, 0, :]
            result[site] = (
                np.real(
                    np.einsum(
                        "ab,ac,bd,cd->",
                        left,
                        zero_slice.conj(),
                        zero_slice,
                        right[site + 1],
                    )
                )
                / norm
            )
            left = np.einsum("ab,asc,bsd->cd", left, tensor.conj(), tensor)
        return result

    def zero_count_distribution(self, counted_qubits: Sequence[int]) -> np.ndarray:
        """Distribution of the number of ``counted_qubits`` measured in ``|0>``.

        Dynamic programming over sites carrying one left environment per
        zero count; uncounted sites are traced out. Cost O(n * Z * chi^3).

        Returns
        -------
        numpy.ndarray
            Shape ``(len(counted_qubits) + 1,)``.
        """
        counted = {int(q) for q in counted_qubits}
        n_counted = len(counted)
        environments = np.zeros((n_counted + 1, 1, 1), dtype=self.dtype)
        environments[0, 0, 0] = 1.0
        for site, tensor in enumerate(self.tensors):
            contributions = [
                np.einsum(
                    "zab,ac,bd->zcd",
                    environments,
                    tensor[:, s, :].conj(),
                    tensor[:, s, :],
                )
                for s in (0, 1)
            ]
            if site in counted:
                updated = contributions[1].copy()
                updated[1:] += contributions[0][:-1]
            else:
                updated = contributions[0] + contributions[1]
            environments = updated
        distribution = np.real(environments[:, 0, 0])
        return distribution / distribution.sum()


def make_simulator(
    backend: str, bits: Sequence[int], dtype
) -> StatevectorSimulator | MPSSimulator:
    """Create a simulator by name.

    Parameters
    ----------
    backend : str
        ``"statevector"`` or ``"mps"``.
    bits : Sequence[int]
        Computational basis input state.
    dtype : numpy dtype
        Amplitude dtype.

    Raises
    ------
    ValueError
        If ``backend`` is unknown.
    """
    if backend == "statevector":
        return StatevectorSimulator(bits, dtype)
    if backend == "mps":
        return MPSSimulator(bits, dtype)
    raise ValueError(
        f"Unknown simulator backend {backend!r}; use 'statevector' or 'mps'"
    )


def resolve_backend(backend: str, n_qubits: int, statevector_max_qubits: int) -> str:
    """Resolve ``"auto"`` to a concrete backend by qubit count.

    Parameters
    ----------
    backend : str
        ``"auto"``, ``"statevector"`` or ``"mps"``.
    n_qubits : int
        Number of qubits of the circuit.
    statevector_max_qubits : int
        Largest qubit count simulated densely when ``backend == "auto"``.
    """
    if backend == "auto":
        return "statevector" if n_qubits <= statevector_max_qubits else "mps"
    if backend in ("statevector", "mps"):
        return backend
    raise ValueError(f"Unknown backend {backend!r}; use 'auto', 'statevector' or 'mps'")
