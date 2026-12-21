"""Check the batched simulator against sQUlearn, the paper's library.

sQUlearn's kernels are slow, so the comparison uses a few data points and
small circuits. It covers every encoding circuit of the study.
"""

from __future__ import annotations

import numpy as np
import pytest
from common import PROJECT_DIR  # noqa: F401  (adds the repository to sys.path)

squlearn = pytest.importorskip("squlearn")

from lib.circuits import (  # noqa: E402
    CIRCUIT_NAMES,
    QUBITS_EQUAL_FEATURES_ONLY,
    _squlearn_circuit,
    build_encoding_circuit,
    build_qiskit_circuit,
)
from lib.kernels import outer_kernel_matrix  # noqa: E402
from lib.statevector import fidelity_matrix, pauli_expectations, simulate  # noqa: E402
from squlearn import Executor  # noqa: E402
from squlearn.encoding_circuit import QiskitEncodingCircuit  # noqa: E402
from squlearn.kernel import FidelityKernel, ProjectedQuantumKernel  # noqa: E402

PARAMETER_SEED = 0
NUM_POINTS = 6


def _reference_circuit(name, num_qubits, num_features, num_layers):
    """Return the sQUlearn object for a circuit of the study."""
    if name in ("YZ_CX", "HighDim", "HZY_CZ", "ChebyshevPQC", "ParamZFeatureMap"):
        return _squlearn_circuit(name, num_qubits, num_features, num_layers)
    circuit, _ = build_qiskit_circuit(name, num_qubits, num_features, num_layers)
    return QiskitEncodingCircuit(circuit)


def _sizes(name):
    """Circuit sizes to test: square, and more qubits than features if allowed."""
    sizes = [(3, 3, 2)]
    if name not in QUBITS_EQUAL_FEATURES_ONLY:
        sizes.append((4, 2, 1))
    return sizes


@pytest.mark.parametrize("name", CIRCUIT_NAMES)
def test_fidelity_kernel_matches_squlearn(name):
    rng = np.random.default_rng(1)
    for num_qubits, num_features, num_layers in _sizes(name):
        features = rng.uniform(-0.9, 0.9, size=(NUM_POINTS, num_features))
        encoding = build_encoding_circuit(
            name, num_qubits, num_features, num_layers, PARAMETER_SEED
        )
        states = simulate(encoding.compiled, features, encoding.parameters)
        ours = fidelity_matrix(states, states).numpy()

        reference = FidelityKernel(
            _reference_circuit(name, num_qubits, num_features, num_layers),
            Executor("pennylane"),
            parameter_seed=PARAMETER_SEED,
        ).evaluate(features)
        np.testing.assert_allclose(ours, reference, atol=1e-8)


@pytest.mark.parametrize("name", CIRCUIT_NAMES)
def test_projected_kernel_matches_squlearn(name):
    rng = np.random.default_rng(2)
    gamma = 0.7
    for num_qubits, num_features, num_layers in _sizes(name):
        features = rng.uniform(-0.9, 0.9, size=(NUM_POINTS, num_features))
        encoding = build_encoding_circuit(
            name, num_qubits, num_features, num_layers, PARAMETER_SEED
        )
        states = simulate(encoding.compiled, features, encoding.parameters)
        projected = pauli_expectations(states, one_body="XYZ", two_body="").numpy()
        ours = outer_kernel_matrix("gaussian", {"gamma": gamma}, projected, projected)

        reference = ProjectedQuantumKernel(
            _reference_circuit(name, num_qubits, num_features, num_layers),
            Executor("pennylane"),
            measurement="XYZ",
            outer_kernel="gaussian",
            gamma=gamma,
            parameter_seed=PARAMETER_SEED,
        ).evaluate(features)
        np.testing.assert_allclose(ours, reference, atol=1e-8)
