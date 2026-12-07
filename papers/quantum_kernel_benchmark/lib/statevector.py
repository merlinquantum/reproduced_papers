"""Batched noiseless statevector simulation of data encoding circuits.

The paper evaluates its kernels with sQUlearn on the PennyLane statevector
device. sQUlearn 0.12 needs 25-110 s for one 240 x 240 projected-kernel Gram
matrix (measured 2026-11-18), which is too slow for the roughly 10^6 kernel
evaluations of the benchmark. This module simulates the *same* circuits (taken
from sQUlearn / Qiskit, see ``lib/circuits.py``) for a whole batch of data
points at once. ``tests/test_kernels_match_squlearn.py`` checks the resulting
kernels against sQUlearn.

Conventions
-----------
* A batch of states is a complex tensor of shape ``(batch, 2**n)``.
* Qubit ``q`` is tensor axis ``q`` of the ``(2,) * n`` view, i.e. qubit 0 is
  the most significant bit of the basis index. This differs from Qiskit's
  little-endian convention, but gates and observables use the same labels, so
  fidelities and Pauli expectation values are unaffected.
* Global phases are dropped (the transpiled circuits differ from the original
  ones by a data-dependent global phase, which no kernel here depends on).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import combinations
from typing import Callable

import numpy as np
import sympy
import torch
from qiskit import QuantumCircuit, transpile
from qiskit.circuit import ParameterExpression

# Every circuit of the study is rewritten to this gate set before simulation.
BASIS_GATES = ("rx", "ry", "rz", "p", "h", "cx", "cz", "crz", "rzz", "rxx", "ryy")
SINGLE_QUBIT_GATES = ("rx", "ry", "rz", "p", "h")
DIAGONAL_PHASE_GATES = ("rz", "p")
COMPLEX_DTYPE = torch.complex128
REAL_DTYPE = torch.float64


@dataclass(frozen=True)
class GateOperation:
    """One gate of a compiled circuit.

    Attributes
    ----------
    name : str
        Gate name, one of ``BASIS_GATES``.
    qubits : tuple of int
        Qubit indices the gate acts on (control first for ``cx`` / ``cz``).
    angle_function : callable or None
        ``angle_function(features, parameters)`` returns the rotation angle as
        a float (data-independent) or an array of shape ``(batch,)``. ``None``
        for gates without an angle.
    """

    name: str
    qubits: tuple[int, ...]
    angle_function: Callable[[np.ndarray, np.ndarray], np.ndarray | float] | None


@dataclass(frozen=True)
class CompiledCircuit:
    """A circuit rewritten as a list of basis-gate operations.

    Attributes
    ----------
    num_qubits : int
        Number of qubits.
    num_features : int
        Number of feature symbols ``x[i]`` the circuit expects.
    num_parameters : int
        Number of trainable symbols ``p[i]`` the circuit expects.
    operations : tuple of GateOperation
        Gates in execution order.
    """

    num_qubits: int
    num_features: int
    num_parameters: int
    operations: tuple[GateOperation, ...]


def _symbol_index(symbol_name: str, prefix: str) -> int:
    """Return ``i`` for a symbol named ``<prefix>[i]``."""
    if not (symbol_name.startswith(prefix + "[") and symbol_name.endswith("]")):
        raise ValueError(
            f"Unexpected circuit symbol '{symbol_name}'; expected '{prefix}[i]'."
        )
    return int(symbol_name[len(prefix) + 1 : -1])


def _make_angle_function(expression, num_features: int, num_parameters: int):
    """Turn a Qiskit gate angle into a vectorized function of (features, p)."""
    if not isinstance(expression, ParameterExpression):
        constant = float(expression)
        return lambda features, parameters: constant

    symbolic = expression.sympify()
    feature_symbols = sympy.symbols([f"x[{i}]" for i in range(num_features)])
    parameter_symbols = sympy.symbols([f"p[{i}]" for i in range(num_parameters)])
    known = {s.name for s in feature_symbols} | {s.name for s in parameter_symbols}
    for symbol in symbolic.free_symbols:
        if symbol.name not in known:
            # Validates the naming convention and the index range.
            prefix = symbol.name.split("[")[0]
            _symbol_index(symbol.name, prefix)
            raise ValueError(f"Circuit symbol '{symbol.name}' is out of range.")
    compiled = sympy.lambdify(
        [feature_symbols, parameter_symbols], symbolic, modules="numpy"
    )

    def angle_function(features: np.ndarray, parameters: np.ndarray):
        # features has shape (batch, num_features); passing its columns makes
        # the result broadcast to shape (batch,).
        return compiled(list(features.T), list(parameters))

    return angle_function


def compile_circuit(
    circuit: QuantumCircuit, num_features: int, num_parameters: int
) -> CompiledCircuit:
    """Rewrite a parameterized Qiskit circuit into basis-gate operations.

    Parameters
    ----------
    circuit : qiskit.QuantumCircuit
        Circuit whose free symbols are named ``x[i]`` (features) and ``p[i]``
        (trainable parameters).
    num_features : int
        Number of feature symbols.
    num_parameters : int
        Number of trainable symbols.

    Returns
    -------
    CompiledCircuit
        Gate list over ``BASIS_GATES``.

    Raises
    ------
    ValueError
        If the transpiled circuit contains a gate outside ``BASIS_GATES`` or a
        symbol that is not ``x[i]`` / ``p[i]``.
    """
    transpiled = transpile(circuit, basis_gates=list(BASIS_GATES), optimization_level=0)
    operations = []
    for instruction in transpiled.data:
        name = instruction.operation.name
        if name == "barrier":
            continue
        if name not in BASIS_GATES:
            raise ValueError(f"Unsupported gate '{name}' after transpilation.")
        qubits = tuple(transpiled.find_bit(q).index for q in instruction.qubits)
        angle_function = None
        if instruction.operation.params:
            angle_function = _make_angle_function(
                instruction.operation.params[0], num_features, num_parameters
            )
        operations.append(GateOperation(name, qubits, angle_function))
    return CompiledCircuit(
        num_qubits=circuit.num_qubits,
        num_features=num_features,
        num_parameters=num_parameters,
        operations=tuple(_fuse_parity_phases(operations)),
    )


def _fuse_parity_phases(operations: list[GateOperation]) -> list[GateOperation]:
    """Replace ``CX(a, b) . RZ/P(b) . CX(a, b)`` by one ``RZZ(a, b)``.

    ``CX RZ(t)_b CX = exp(-i t Z_a Z_b / 2) = RZZ(t)``, and ``P(t)`` equals
    ``RZ(t)`` up to a global phase. Qiskit's ZZ feature map is built from this
    pattern, so fusing it cuts its gate count by almost three.
    """
    fused: list[GateOperation] = []
    index = 0
    while index < len(operations):
        window = operations[index : index + 3]
        if (
            len(window) == 3
            and window[0].name == "cx"
            and window[2].name == "cx"
            and window[0].qubits == window[2].qubits
            and window[1].name in DIAGONAL_PHASE_GATES
            and window[1].qubits == (window[0].qubits[1],)
        ):
            fused.append(
                GateOperation("rzz", window[0].qubits, window[1].angle_function)
            )
            index += 3
        else:
            fused.append(operations[index])
            index += 1
    return fused


def _broadcast_angle(angle, batch: int, trailing_dims: int, device) -> torch.Tensor:
    """Return the angle as a tensor broadcastable over ``trailing_dims`` axes."""
    tensor = torch.as_tensor(angle, dtype=REAL_DTYPE, device=device)
    if tensor.ndim == 1:
        tensor = tensor.view(batch, *([1] * trailing_dims))
    return tensor


def _apply_single_qubit(
    states: torch.Tensor, name: str, qubit: int, num_qubits: int, angle
) -> torch.Tensor:
    """Apply a gate of ``SINGLE_QUBIT_GATES`` on one qubit of every state."""
    batch = states.shape[0]
    # Shape (batch, 2**qubit, 2, 2**(n - qubit - 1)): the size-2 axis is the
    # target qubit.
    view = states.view(batch, 2**qubit, 2, 2 ** (num_qubits - qubit - 1))
    amplitude_0 = view[:, :, 0, :]
    amplitude_1 = view[:, :, 1, :]
    if name in DIAGONAL_PHASE_GATES:
        # Diagonal gates only multiply amplitudes, so they are applied in place.
        theta = _broadcast_angle(angle, batch, 2, states.device)
        if name == "p":
            amplitude_1.mul_(torch.complex(torch.cos(theta), torch.sin(theta)))
        else:
            cos, sin = torch.cos(theta / 2.0), torch.sin(theta / 2.0)
            amplitude_0.mul_(torch.complex(cos, -sin))
            amplitude_1.mul_(torch.complex(cos, sin))
        return states
    if name == "h":
        factor = 1.0 / math.sqrt(2.0)
        new_0 = (amplitude_0 + amplitude_1) * factor
        new_1 = (amplitude_0 - amplitude_1) * factor
    else:
        half = _broadcast_angle(angle, batch, 2, states.device) / 2.0
        cos, sin = torch.cos(half), torch.sin(half)
        if name == "rx":
            new_0 = cos * amplitude_0 - 1j * sin * amplitude_1
            new_1 = -1j * sin * amplitude_0 + cos * amplitude_1
        elif name == "ry":
            new_0 = cos * amplitude_0 - sin * amplitude_1
            new_1 = sin * amplitude_0 + cos * amplitude_1
        else:
            raise ValueError(f"Unsupported single-qubit gate '{name}'.")
    return torch.stack((new_0, new_1), dim=2).reshape(batch, -1)


def _apply_two_qubit(
    states: torch.Tensor,
    name: str,
    first: int,
    second: int,
    num_qubits: int,
    angle,
) -> torch.Tensor:
    """Apply a two-qubit gate on every state.

    ``first`` is the control for ``cx`` / ``cz`` / ``crz``. Conventions follow
    Qiskit: ``RZZ(t) = exp(-i t ZZ / 2)``, likewise ``RXX`` and ``RYY``;
    ``CRZ(t)`` applies ``RZ(t)`` on the target when the control is 1.
    """
    batch = states.shape[0]
    tensor = states.view(batch, *([2] * num_qubits))
    # Selecting the first qubit's axis removes it, which shifts later axes.
    second_axis = 1 + second if second < first else second
    if name == "cx":
        block = tensor.select(1 + first, 1)
        block.copy_(block.flip(dims=(second_axis,)))
        return states
    if name == "cz":
        tensor.select(1 + first, 1).select(second_axis, 1).neg_()
        return states

    if name in ("crz", "rzz"):
        # Diagonal gates, applied in place on the four (first, second) blocks.
        half = _broadcast_angle(angle, batch, num_qubits - 2, states.device) / 2.0
        minus = torch.complex(torch.cos(half), -torch.sin(half))
        plus = torch.complex(torch.cos(half), torch.sin(half))
        if name == "crz":
            block = tensor.select(1 + first, 1)
            block.select(second_axis, 0).mul_(minus)
            block.select(second_axis, 1).mul_(plus)
            return states
        for bit_first in (0, 1):
            block = tensor.select(1 + first, bit_first)
            for bit_second in (0, 1):
                # Even parity: Z Z eigenvalue +1, phase exp(-i t / 2).
                phase = minus if bit_first == bit_second else plus
                block.select(second_axis, bit_second).mul_(phase)
        return states
    if name in ("rxx", "ryy"):
        # XX|ab> = |a'b'> and YY|ab> = -(-1)^(a+b) |a'b'>, with a', b' the
        # flipped bits, so both gates mix each amplitude with its double flip:
        # RXX = cos - i sin XX and RYY = cos - i sin YY.
        partner = tensor.flip(dims=(1 + first, 1 + second))
        if name == "ryy":
            for bit in (0, 1):
                partner.select(1 + first, bit).select(second_axis, bit).neg_()
        half = _broadcast_angle(angle, batch, num_qubits, states.device) / 2.0
        mixed = torch.cos(half) * tensor - 1j * torch.sin(half) * partner
        return mixed.reshape(batch, -1)
    raise ValueError(f"Unsupported two-qubit gate '{name}'.")


def simulate(
    compiled: CompiledCircuit,
    features: np.ndarray,
    parameters: np.ndarray,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Simulate the circuit for every row of ``features``.

    Parameters
    ----------
    compiled : CompiledCircuit
        Output of :func:`compile_circuit`.
    features : numpy.ndarray
        Encoded data, shape ``(batch, num_features)``.
    parameters : numpy.ndarray
        Values of the trainable symbols, shape ``(num_parameters,)``.
    device : torch.device or str
        Device holding the states. Default value is "cpu".

    Returns
    -------
    torch.Tensor
        States ``U(x, p)|0...0>``, shape ``(batch, 2**num_qubits)``,
        ``complex128``.

    Raises
    ------
    ValueError
        If ``features`` or ``parameters`` have the wrong shape, or if a gate
        angle is not finite (for example ``arccos`` outside ``[-1, 1]``).
    """
    features = np.asarray(features, dtype=np.float64)
    parameters = np.asarray(parameters, dtype=np.float64)
    if features.ndim != 2 or features.shape[1] != compiled.num_features:
        raise ValueError(
            f"features must have shape (batch, {compiled.num_features}), "
            f"got {features.shape}."
        )
    if parameters.shape != (compiled.num_parameters,):
        raise ValueError(
            f"parameters must have shape ({compiled.num_parameters},), "
            f"got {parameters.shape}."
        )
    batch, num_qubits = features.shape[0], compiled.num_qubits
    states = torch.zeros((batch, 2**num_qubits), dtype=COMPLEX_DTYPE, device=device)
    states[:, 0] = 1.0
    for operation in compiled.operations:
        angle = None
        if operation.angle_function is not None:
            angle = np.asarray(operation.angle_function(features, parameters))
            if not np.all(np.isfinite(angle)):
                raise ValueError(
                    f"Non-finite angle for gate '{operation.name}' on qubits "
                    f"{operation.qubits}; check the feature range."
                )
        if operation.name in SINGLE_QUBIT_GATES:
            states = _apply_single_qubit(
                states, operation.name, operation.qubits[0], num_qubits, angle
            )
        else:
            states = _apply_two_qubit(
                states, operation.name, *operation.qubits, num_qubits, angle
            )
    return states


def fidelity_matrix(states_a: torch.Tensor, states_b: torch.Tensor) -> torch.Tensor:
    """Return ``|<a_i|b_j>|^2`` for all pairs (paper Eq. 4).

    Parameters
    ----------
    states_a : torch.Tensor
        Shape ``(n_a, 2**n)``.
    states_b : torch.Tensor
        Shape ``(n_b, 2**n)``.

    Returns
    -------
    torch.Tensor
        Real matrix of shape ``(n_a, n_b)``.
    """
    overlaps = states_a.conj() @ states_b.T
    return overlaps.real**2 + overlaps.imag**2


def _z_sign_columns(num_qubits: int, device) -> torch.Tensor:
    """Return the ``(2**n, n)`` matrix of Z eigenvalues per basis state."""
    indices = torch.arange(2**num_qubits, device=device)
    columns = []
    for qubit in range(num_qubits):
        bit = (indices >> (num_qubits - 1 - qubit)) & 1
        columns.append(1.0 - 2.0 * bit.to(REAL_DTYPE))
    return torch.stack(columns, dim=1)


def pauli_expectations(
    states: torch.Tensor, one_body: str, two_body: str
) -> torch.Tensor:
    """Return Pauli expectation values used as projected-kernel features.

    Parameters
    ----------
    states : torch.Tensor
        Shape ``(batch, 2**n)``.
    one_body : str
        Pauli letters (subset of ``"XYZ"``) measured on every single qubit,
        ``<P_i>`` (paper Eq. 11, one feature per qubit).
    two_body : str
        Pauli letters measured on every qubit pair ``i < j``, ``<P_i P_j>``
        (paper Eq. 13, one feature per pair).

    Returns
    -------
    torch.Tensor
        Real tensor of shape ``(batch, n_features)``. Column order: all
        one-body blocks in the order of ``one_body``, then all two-body blocks
        in the order of ``two_body``; within a block, qubits (pairs) in
        ascending (lexicographic) order.

    Raises
    ------
    ValueError
        If no observable is requested or a letter is not X, Y or Z.
    """
    if not one_body and not two_body:
        raise ValueError("At least one Pauli observable is required.")
    for letter in set(one_body) | set(two_body):
        if letter not in "XYZ":
            raise ValueError(f"Unknown Pauli letter '{letter}'.")
    num_qubits = int(round(math.log2(states.shape[1])))
    signs = _z_sign_columns(num_qubits, states.device)
    pairs = list(combinations(range(num_qubits), 2))
    pair_signs = None
    if two_body:
        pair_signs = torch.stack([signs[:, i] * signs[:, j] for i, j in pairs], dim=1)

    probabilities_by_basis: dict[str, torch.Tensor] = {}
    for letter in dict.fromkeys(one_body + two_body):
        # Diagonal gates act in place, so work on a copy of the caller's states.
        rotated = states.clone() if letter == "Y" else states
        # Rotate the measured Pauli onto Z: X = H Z H, Y = (S H) Z (S H)^dagger.
        # rz(-pi/2) equals S^dagger up to a global phase.
        for qubit in range(num_qubits):
            if letter == "Y":
                rotated = _apply_single_qubit(
                    rotated, "rz", qubit, num_qubits, -math.pi / 2
                )
            if letter in "XY":
                rotated = _apply_single_qubit(rotated, "h", qubit, num_qubits, None)
        probabilities_by_basis[letter] = rotated.real**2 + rotated.imag**2

    blocks = [probabilities_by_basis[letter] @ signs for letter in one_body]
    blocks += [probabilities_by_basis[letter] @ pair_signs for letter in two_body]
    return torch.cat(blocks, dim=1)
