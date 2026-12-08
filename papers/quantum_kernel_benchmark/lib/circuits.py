"""The nine data encoding circuits of the paper (Appendix C).

Five circuits come from sQUlearn's circuit library, two from Qiskit's feature
maps and two are small layered circuits that the authors define in their
QKMTuner helper (``separable_encoding_circuit`` and
``hardware_efficient_encoding`` with ``gate="rx"``); the latter two are
re-implemented here from the paper's description (App. C.6, C.7).

Trainable circuit parameters are not trained in the main study: they are drawn
once with sQUlearn's ``generate_initial_parameters(seed=parameter_seed)``,
which is what sQUlearn's kernels do for ``parameter_seed`` (paper Sec. 3.1).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from qc_executor import Parameters
from qiskit import QuantumCircuit
from qiskit.circuit import ParameterVector
from qiskit.circuit.library import z_feature_map, zz_feature_map
from squlearn.encoding_circuit import (
    ChebyshevPQC,
    HighDimEncodingCircuit,
    HubregtsenEncodingCircuit,
    ParamZFeatureMap,
    YZ_CX_EncodingCircuit,
)

from .statevector import CompiledCircuit, compile_circuit

# Order of Appendix C / Fig. 8 of the paper.
CIRCUIT_NAMES = (
    "YZ_CX",
    "HighDim",
    "HZY_CZ",
    "ChebyshevPQC",
    "ParamZFeatureMap",
    "SeparableRx",
    "HardwareEfficientRx",
    "ZFeatureMap",
    "ZZFeatureMap",
)
# Circuits whose Qiskit definition fixes the qubit count to the feature count.
QUBITS_EQUAL_FEATURES_ONLY = ("ZFeatureMap", "ZZFeatureMap")
# ChebyshevPQC encodes features through arccos(x), so features must lie in
# [-1, 1] (paper footnote 4).
ARCCOS_CIRCUITS = ("ChebyshevPQC",)


@dataclass(frozen=True)
class EncodingCircuit:
    """A compiled encoding circuit with fixed trainable parameters.

    Attributes
    ----------
    name : str
        One of ``CIRCUIT_NAMES``.
    num_qubits, num_features, num_layers : int
        Circuit size.
    compiled : CompiledCircuit
        Basis-gate program for ``lib.statevector.simulate``.
    parameters : numpy.ndarray
        Values of the trainable symbols ``p[i]``, shape ``(num_parameters,)``.
    feature_bounds : tuple of float or None
        Closed interval the encoded features must stay in, or None.
    """

    name: str
    num_qubits: int
    num_features: int
    num_layers: int
    compiled: CompiledCircuit
    parameters: np.ndarray
    feature_bounds: tuple[float, float] | None


def _squlearn_circuit(name: str, num_qubits: int, num_features: int, num_layers: int):
    """Instantiate the sQUlearn encoding circuit behind a paper name."""
    if name == "YZ_CX":
        return YZ_CX_EncodingCircuit(
            num_qubits=num_qubits, num_layers=num_layers, num_features=num_features
        )
    if name == "HighDim":
        return HighDimEncodingCircuit(
            num_qubits=num_qubits, num_features=num_features, num_layers=num_layers
        )
    if name == "HZY_CZ":
        # The paper's "HZY_CZ_EncodingCircuit" (Hubregtsen et al.) is named
        # HubregtsenEncodingCircuit in sQUlearn 0.12.
        return HubregtsenEncodingCircuit(
            num_qubits=num_qubits, num_layers=num_layers, num_features=num_features
        )
    if name == "ChebyshevPQC":
        return ChebyshevPQC(
            num_qubits=num_qubits, num_layers=num_layers, num_features=num_features
        )
    if name == "ParamZFeatureMap":
        # App. C.5: "introduces additional CNOT gates between the default
        # rotation gates", i.e. the entangling variant.
        return ParamZFeatureMap(
            num_qubits=num_qubits,
            num_layers=num_layers,
            num_features=num_features,
            entangling=True,
        )
    raise ValueError(f"'{name}' is not a sQUlearn-backed circuit.")


def _layered_rx_circuit(
    num_qubits: int, num_features: int, num_layers: int, entangle: bool
) -> QuantumCircuit:
    """Build SeparableRx (no entanglement) or HardwareEfficientRx (CX chain).

    Every layer applies ``RX(x[i mod d])`` on qubit ``i``; the hardware
    efficient variant then applies ``CX(i, i + 1)`` along the chain.
    """
    features = ParameterVector("x", num_features)
    circuit = QuantumCircuit(num_qubits)
    for _ in range(num_layers):
        for qubit in range(num_qubits):
            circuit.rx(features[qubit % num_features], qubit)
        if entangle:
            for qubit in range(num_qubits - 1):
                circuit.cx(qubit, qubit + 1)
    return circuit


def build_qiskit_circuit(
    name: str, num_qubits: int, num_features: int, num_layers: int
) -> tuple[QuantumCircuit, int]:
    """Return the Qiskit circuit of an encoding and its trainable-symbol count.

    Parameters
    ----------
    name : str
        One of ``CIRCUIT_NAMES``.
    num_qubits : int
        Number of qubits.
    num_features : int
        Number of data features.
    num_layers : int
        Number of layers (Qiskit feature maps: ``reps``).

    Returns
    -------
    tuple
        ``(circuit, num_parameters)``; symbols are named ``x[i]`` and ``p[i]``.

    Raises
    ------
    ValueError
        If the name is unknown or the size is not supported by the circuit.
    """
    if name not in CIRCUIT_NAMES:
        raise ValueError(f"Unknown encoding circuit '{name}'.")
    if name in QUBITS_EQUAL_FEATURES_ONLY:
        if num_qubits != num_features:
            raise ValueError(f"{name} requires num_qubits == num_features.")
        builder = z_feature_map if name == "ZFeatureMap" else zz_feature_map
        return builder(num_features, reps=num_layers, parameter_prefix="x"), 0
    if name == "SeparableRx":
        return _layered_rx_circuit(num_qubits, num_features, num_layers, False), 0
    if name == "HardwareEfficientRx":
        return _layered_rx_circuit(num_qubits, num_features, num_layers, True), 0
    squlearn_circuit = _squlearn_circuit(name, num_qubits, num_features, num_layers)
    num_parameters = squlearn_circuit.num_parameters
    circuit = squlearn_circuit.get_circuit(
        Parameters("x", num_features), Parameters("p", num_parameters)
    ).qiskit_circuit
    return circuit, num_parameters


def initial_parameters(
    name: str, num_qubits: int, num_features: int, num_layers: int, parameter_seed: int
) -> np.ndarray:
    """Return the fixed values of the trainable symbols of a circuit.

    Parameters
    ----------
    name : str
        One of ``CIRCUIT_NAMES``.
    num_qubits, num_features, num_layers : int
        Circuit size.
    parameter_seed : int
        Seed passed to sQUlearn's ``generate_initial_parameters``.

    Returns
    -------
    numpy.ndarray
        Shape ``(num_parameters,)``; empty for circuits without ``p``.
    """
    if name in ("SeparableRx", "HardwareEfficientRx", *QUBITS_EQUAL_FEATURES_ONLY):
        return np.zeros(0)
    squlearn_circuit = _squlearn_circuit(name, num_qubits, num_features, num_layers)
    if squlearn_circuit.num_parameters == 0:
        return np.zeros(0)
    return np.asarray(
        squlearn_circuit.generate_initial_parameters(
            num_features=num_features, seed=parameter_seed
        ),
        dtype=np.float64,
    )


def build_encoding_circuit(
    name: str, num_qubits: int, num_features: int, num_layers: int, parameter_seed: int
) -> EncodingCircuit:
    """Build and compile one encoding circuit.

    Parameters
    ----------
    name : str
        One of ``CIRCUIT_NAMES``.
    num_qubits : int
        Number of qubits.
    num_features : int
        Number of data features.
    num_layers : int
        Number of layers.
    parameter_seed : int
        Seed of the fixed trainable parameters.

    Returns
    -------
    EncodingCircuit
        Compiled circuit with its parameter values.
    """
    circuit, num_parameters = build_qiskit_circuit(
        name, num_qubits, num_features, num_layers
    )
    return EncodingCircuit(
        name=name,
        num_qubits=num_qubits,
        num_features=num_features,
        num_layers=num_layers,
        compiled=compile_circuit(circuit, num_features, num_parameters),
        parameters=initial_parameters(
            name, num_qubits, num_features, num_layers, parameter_seed
        ),
        feature_bounds=(-1.0, 1.0) if name in ARCCOS_CIRCUITS else None,
    )
