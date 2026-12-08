"""Qiskit realisation of one CUA block (paper eqs. 3-4, Methods).

The input 2^n-vector slice is amplitude encoded with ``initialize``, the
trained block is applied as a ``UnitaryGate`` and all qubits are measured.

Matrix convention: our adapter applies ``y = Q x`` to column vectors
(``lib/adapters.py``), and Qiskit's ``UnitaryGate(M)`` maps a statevector
``v`` (little-endian basis index) to ``M v``, so the gate is ``UnitaryGate(Q)``.
The paper applies ``UnitaryGate(Q^T)`` and attributes the transpose to a
"column-major" convention; that is consistent with a training code that
multiplies row vectors (``x @ Q``). ``Q^T`` of a Cayley block is the Cayley
block of ``-K``, so the convention changes nothing physically; the
test-suite checks that our gate reproduces ``|Q x|``.

Total infidelity follows the bookkeeping of Extended Data Table 4, which our
check reproduces from its own gate counts (2Q: 20 SX, 4 CZ -> lambda_1Q =
0.005, lambda_2Q = 0.007, lambda = 0.012, eps_ro = 0.014).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Median ibm_basquecountry (Heron r2) error rates quoted in Methods.
HERON_R2_ERRORS = {"sx": 2.45e-4, "x": 2.45e-4, "cz": 1.78e-3, "readout": 6.8e-3}
HERON_R2_BASIS = ("cz", "rx", "rz", "sx", "x")


@dataclass(frozen=True)
class GateBudget:
    """Transpiled gate counts and the derived infidelities of one block."""

    n_qubits: int
    counts: dict[str, int]
    depth: int
    lambda_1q: float
    lambda_2q: float
    total_lambda: float
    readout_error: float


def block_circuit(block: np.ndarray, x: np.ndarray, measure: bool = True):
    """Encode ``x / ||x||``, apply ``block`` and optionally measure.

    Parameters
    ----------
    block : numpy.ndarray
        Real orthogonal ``2^n x 2^n`` matrix.
    x : numpy.ndarray
        Input slice of length ``2^n`` (non-zero).
    measure : bool
        Append measurements of all qubits. Default value is True.

    Returns
    -------
    qiskit.QuantumCircuit
        The encode-unitary(-measure) circuit.
    """
    from qiskit import QuantumCircuit
    from qiskit.circuit.library import UnitaryGate

    dim = block.shape[0]
    n_qubits = int(round(np.log2(dim)))
    if 2**n_qubits != dim or block.shape != (dim, dim) or x.shape != (dim,):
        raise ValueError("block must be 2^n x 2^n and x of length 2^n")
    norm = np.linalg.norm(x)
    if norm == 0:
        raise ValueError("Cannot amplitude-encode an all-zero slice")
    circuit = QuantumCircuit(n_qubits)
    circuit.initialize((x / norm).astype(complex), range(n_qubits))
    circuit.append(UnitaryGate(block), range(n_qubits))
    if measure:
        circuit.measure_all()
    return circuit


def output_magnitudes(block: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Noiseless ``sqrt(p_k) * ||x||`` from the exact circuit statevector."""
    from qiskit.quantum_info import Statevector

    state = Statevector(block_circuit(block, x, measure=False))
    return np.sqrt(state.probabilities()) * np.linalg.norm(x)


def gate_budget(
    block: np.ndarray,
    x: np.ndarray,
    errors: dict[str, float] = HERON_R2_ERRORS,
    basis_gates: tuple[str, ...] = HERON_R2_BASIS,
    optimization_level: int = 3,
    seed_transpiler: int = 0,
) -> GateBudget:
    """Transpile one block circuit and derive its total gate infidelity.

    ``lambda_1Q = 1 - prod(1 - e_g)^{n_g}`` over single-qubit gates (RZ is
    virtual and error-free), ``lambda_2Q`` likewise over CZ,
    ``lambda = 1 - (1 - lambda_1Q)(1 - lambda_2Q)`` and the n-qubit readout
    error ``1 - (1 - e_ro)^n``.

    Returns
    -------
    GateBudget
        Counts, depth and infidelities.
    """
    from qiskit import transpile

    circuit = block_circuit(block, x, measure=True)
    transpiled = transpile(
        circuit,
        basis_gates=list(basis_gates) + ["measure", "reset"],
        optimization_level=optimization_level,
        seed_transpiler=seed_transpiler,
    )
    counts = {name: int(n) for name, n in transpiled.count_ops().items()}
    survive_1q = 1.0
    for gate in ("sx", "x", "rx"):
        survive_1q *= (1.0 - errors.get(gate, errors["sx"])) ** counts.get(gate, 0)
    survive_2q = (1.0 - errors["cz"]) ** counts.get("cz", 0)
    n_qubits = circuit.num_qubits
    return GateBudget(
        n_qubits=n_qubits,
        counts=counts,
        depth=int(transpiled.depth()),
        lambda_1q=1.0 - survive_1q,
        lambda_2q=1.0 - survive_2q,
        total_lambda=1.0 - survive_1q * survive_2q,
        readout_error=1.0 - (1.0 - errors["readout"]) ** n_qubits,
    )


def paper_infidelity(n_sx: int, n_cz: int, n_qubits: int) -> dict[str, float]:
    """Infidelities from gate counts with the Heron r2 rates (ED Table 4)."""
    lambda_1q = 1.0 - (1.0 - HERON_R2_ERRORS["sx"]) ** n_sx
    lambda_2q = 1.0 - (1.0 - HERON_R2_ERRORS["cz"]) ** n_cz
    return {
        "lambda_1q": lambda_1q,
        "lambda_2q": lambda_2q,
        "total_lambda": 1.0 - (1.0 - lambda_1q) * (1.0 - lambda_2q),
        "readout_error": 1.0 - (1.0 - HERON_R2_ERRORS["readout"]) ** n_qubits,
    }
