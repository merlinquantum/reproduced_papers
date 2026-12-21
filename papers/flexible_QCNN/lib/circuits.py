"""Gate-level Qiskit construction of the QCNNFS layers (arXiv 2412.00645 v1, Sec. III).

Register names follow the paper: c1-c8 for convolution (Fig. 3), p1-p7 for
pooling (Fig. 5), f1-f6 for the fully connected layer (Eqs. 28-31). All
integers are little-endian (qubit 0 is the least significant bit), as in Qiskit.

Deviations needed to make the circuits well defined, also recorded in LOG.md:

* Index registers are prepared in an exact uniform superposition over the
  valid values (``StatePreparation``). The paper's ``H^{2 ceil(log M')}``
  also superposes out-of-range positions when M' is not a power of two.
* The stride register holds ``s.bit_length()`` qubits. The paper's
  ``ceil(log s)`` is 0 for s = 1, which cannot store the value 1.
* Data loading ``O~`` (Fig. 2) has two variants. ``"multiplexed"`` is a
  uniformly controlled Ry with exact angles, standing in for an ideal QRAM.
  ``"qram"`` follows Fig. 2: an L-bit angle register is filled by a
  lookup-table oracle (multi-controlled X), then drives controlled
  ``R(2^-l pi)`` rotations, then is uncomputed.
* The good branch for QAE is ``c5 = 0`` (conv), as in Eq. (12).
* Pooling and FC inputs are prepared by state preparation from re-encoded
  values ("measurement and recoding", Sec. V), with ``feature_bits``-bit
  fixed-point codes on [-1, 1].
* The arithmetic unit ``U_f`` of step S1.8, which writes r' into register c9,
  is not built. Sec. V reads features by measurement instead.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from qiskit import QuantumCircuit, QuantumRegister, transpile
from qiskit.circuit.library import HGate, QFTGate, StatePreparation, UCRYGate
from qiskit.quantum_info import Statevector
from qiskit_aer import AerSimulator

from .qcnnfs import output_side

LOADING_MODES = ("multiplexed", "qram")


def index_bits(num_values: int) -> int:
    """Qubits needed to index ``num_values`` values (at least one)."""
    return max(1, math.ceil(math.log2(num_values)))


def _uniform_preparation(num_values: int, num_qubits: int) -> StatePreparation:
    amplitudes = np.zeros(2**num_qubits)
    amplitudes[:num_values] = 1 / math.sqrt(num_values)
    return StatePreparation(amplitudes)


def add_shifted(
    circuit: QuantumCircuit,
    addend: list,
    target: list,
    shift: int = 0,
    controls: list | tuple = (),
) -> None:
    """Draper QFT adder: ``target += addend * 2^shift`` (mod ``2^len(target)``).

    This is the in-place adder of Lemma 4 (Ruiz-Perez and Garcia-Escartin
    2017). The addend register is left unchanged, and the optional controls
    condition the whole addition.
    """
    width = len(target)
    circuit.append(QFTGate(width), target)
    for addend_bit, addend_qubit in enumerate(addend):
        for target_bit, target_qubit in enumerate(target):
            power = addend_bit + shift + target_bit
            if power >= width:
                continue
            angle = 2 * math.pi * 2**power / 2**width
            circuit.mcp(angle, [*controls, addend_qubit], target_qubit)
    circuit.append(QFTGate(width).inverse(), target)


def _set_classical_value(circuit: QuantumCircuit, register, value: int) -> None:
    for bit in range(len(register)):
        if (value >> bit) & 1:
            circuit.x(register[bit])


def _angle_from_amplitude(amplitude: float) -> float:
    """Ry angle with ``Ry(angle)|0> = amplitude |0> + sqrt(1 - amplitude^2) |1>``."""
    return 2.0 * math.acos(float(np.clip(amplitude, -1.0, 1.0)))


def quantize_angle(theta: float, angle_bits: int) -> float:
    """Round ``theta / pi`` to ``angle_bits`` binary digits (Sec. III A).

    The code is clamped to ``2^L - 1``, so ``theta = pi`` cannot be stored
    exactly. Pixels are non-negative (``theta <= pi/2``) and never hit the
    clamp; kernel weights equal to -1 would.
    """
    code = min(round(theta / math.pi * 2**angle_bits), 2**angle_bits - 1)
    return math.pi * code / 2**angle_bits


def quantize_feature(value: float, feature_bits: int) -> tuple[int, float]:
    """Fixed-point code on [-1, 1] used when re-encoding a measured feature."""
    levels = 2**feature_bits - 1
    code = int(round((float(np.clip(value, -1.0, 1.0)) + 1.0) / 2.0 * levels))
    return code, -1.0 + 2.0 * code / levels


def _load_amplitudes(
    circuit: QuantumCircuit,
    target,
    address: list,
    amplitudes: dict[int, float],
    flag,
    loading: str,
    angle_register=None,
) -> None:
    """Apply ``O~`` (Eq. 4): rotate ``target`` by the amplitude stored at ``address``.

    The rotation acts only when ``flag`` is 0 (register c5 in S1.5).
    ``amplitudes`` maps the little-endian address integer to the encoded
    amplitude. Addresses that are not in the map receive no rotation.
    """
    if loading not in LOADING_MODES:
        raise ValueError(f"Unknown loading mode {loading!r}; expected {LOADING_MODES}")
    width = len(address)
    if loading == "multiplexed":
        angles = [0.0] * 2 ** (width + 1)
        for index, amplitude in amplitudes.items():
            angles[index] = _angle_from_amplitude(amplitude)
        circuit.append(UCRYGate(angles), [target, *address, flag])
        return

    angle_bits = len(angle_register)
    controls = [*address, flag]
    codes = {
        index: min(
            round(math.acos(float(np.clip(a, -1, 1))) / math.pi * 2**angle_bits),
            2**angle_bits - 1,
        )
        for index, a in amplitudes.items()
    }

    def oracle() -> None:
        # Lookup-table QRAM: write the L-bit angle code of each address
        # (flag = 0 is the most significant control, so ctrl_state = index).
        for index, code in codes.items():
            for bit in range(angle_bits):
                if (code >> bit) & 1:
                    circuit.mcx(controls, angle_register[bit], ctrl_state=index)

    oracle()
    # R(theta) ~ prod_l R(theta_l 2^-l pi) (Sec. III A); Ry takes twice the angle.
    for bit in range(angle_bits):
        circuit.cry(2 * math.pi * 2**bit / 2**angle_bits, angle_register[bit], target)
    oracle()


@dataclass
class ConvCircuit:
    """Convolution-layer circuit and its registers.

    Attributes
    ----------
    circuit : qiskit.QuantumCircuit
        Index preparation of c1 followed by ``operator`` (A in Lemma 2).
    operator : qiskit.QuantumCircuit
        The state-preparation unitary ``A_m'`` (steps S1.0-S1.6 without c1).
    registers : dict
        Named registers: c1x, c1y, c2i, c2j, c3, c4x, c4y, c5, c6, c7 and,
        for ``"qram"`` loading, ``angle``.
    work_qubits : list
        Qubits acted on by ``A`` (everything except c1); the reflection S0
        of the Grover operator acts on them.
    conv_side : int
        M'.
    """

    circuit: QuantumCircuit
    operator: QuantumCircuit
    registers: dict
    work_qubits: list
    conv_side: int


def build_conv_circuit(
    image: np.ndarray,
    kernel: np.ndarray,
    stride: int,
    loading: str = "multiplexed",
    angle_bits: int | None = None,
) -> ConvCircuit:
    """Build steps S1.0-S1.6 of the quantum convolution layer.

    Parameters
    ----------
    image : numpy.ndarray
        ``(M, M)`` image with unit Frobenius norm and non-negative pixels.
    kernel : numpy.ndarray
        ``(N, N)`` kernel (normalised here to unit Frobenius norm).
    stride : int
        Convolution stride s.
    loading : str
        ``"multiplexed"`` or ``"qram"``. Default value is "multiplexed".
    angle_bits : int | None
        L, the angle precision. Required for ``"qram"``. Default value is None.

    Returns
    -------
    ConvCircuit
        Circuit, A operator and registers.
    """
    image_side = image.shape[0]
    kernel_size = kernel.shape[0]
    conv_side = output_side(image_side, kernel_size, stride)
    kernel = kernel / np.linalg.norm(kernel)

    pos_bits = index_bits(conv_side)
    off_bits = index_bits(kernel_size)
    img_bits = index_bits(image_side)
    regs = {
        "c1x": QuantumRegister(pos_bits, "c1x"),
        "c1y": QuantumRegister(pos_bits, "c1y"),
        "c2i": QuantumRegister(off_bits, "c2i"),
        "c2j": QuantumRegister(off_bits, "c2j"),
        "c3": QuantumRegister(stride.bit_length(), "c3"),
        "c4x": QuantumRegister(img_bits, "c4x"),
        "c4y": QuantumRegister(img_bits, "c4y"),
        "c5": QuantumRegister(1, "c5"),
        "c6": QuantumRegister(1, "c6"),
        "c7": QuantumRegister(1, "c7"),
    }
    if loading == "qram":
        if angle_bits is None:
            raise ValueError("loading='qram' needs angle_bits (L).")
        regs["angle"] = QuantumRegister(angle_bits, "angle")
    elif loading != "multiplexed":
        raise ValueError(f"Unknown loading mode {loading!r}; expected {LOADING_MODES}")

    circuit = QuantumCircuit(*regs.values(), name="conv")
    operator = QuantumCircuit(*regs.values(), name="A_conv")

    # S1.0: positions (x', y') in c1 and kernel offsets (i, j) in c2.
    position_prep = _uniform_preparation(conv_side, pos_bits)
    circuit.append(position_prep, regs["c1x"])
    circuit.append(position_prep, regs["c1y"])
    offset_prep = _uniform_preparation(kernel_size, off_bits)
    operator.append(offset_prep, regs["c2i"])
    operator.append(offset_prep, regs["c2j"])

    # S1.1-S1.3: write s into c3, compute x = x' s + i and y = y' s + j into
    # c4 with stride-controlled shifted additions, then clear c3.
    _set_classical_value(operator, regs["c3"], stride)
    for bit in range(len(regs["c3"])):
        control = [regs["c3"][bit]]
        add_shifted(operator, list(regs["c1x"]), list(regs["c4x"]), bit, control)
        add_shifted(operator, list(regs["c1y"]), list(regs["c4y"]), bit, control)
    add_shifted(operator, list(regs["c2i"]), list(regs["c4x"]))
    add_shifted(operator, list(regs["c2j"]), list(regs["c4y"]))
    _set_classical_value(operator, regs["c3"], stride)

    # S1.4-S1.6: Hadamard on c5, load r~_m into c6 and w~_n into c7 when
    # c5 = 0, Hadamard on c5 again.
    operator.h(regs["c5"][0])
    pixel_amplitudes = {
        y + (x << img_bits): float(image[x, y])
        for x in range(image_side)
        for y in range(image_side)
    }
    kernel_amplitudes = {
        j + (i << off_bits): float(kernel[i, j])
        for i in range(kernel_size)
        for j in range(kernel_size)
    }
    angle_register = regs.get("angle")
    _load_amplitudes(
        operator,
        regs["c6"][0],
        [*regs["c4y"], *regs["c4x"]],
        pixel_amplitudes,
        regs["c5"][0],
        loading,
        angle_register,
    )
    _load_amplitudes(
        operator,
        regs["c7"][0],
        [*regs["c2j"], *regs["c2i"]],
        kernel_amplitudes,
        regs["c5"][0],
        loading,
        angle_register,
    )
    operator.h(regs["c5"][0])

    circuit.compose(operator, inplace=True)
    work = [q for name, reg in regs.items() if name not in ("c1x", "c1y") for q in reg]
    return ConvCircuit(circuit, operator, regs, work, conv_side)


def append_controlled_grover(
    circuit: QuantumCircuit, conv: ConvCircuit, control
) -> None:
    """Append controlled ``Q = -A S0 A^dagger S_chi`` (Lemma 2) to ``circuit``.

    Only the reflections and the global sign need the control. When the
    control is off, ``A A^dagger = I``, so ``A`` and ``A^dagger`` run
    unconditionally. ``S_chi`` flips the sign of the good branch (c5 = 0).
    ``S0`` flips the sign of the all-zero state of A's work qubits.
    """
    flag = conv.registers["c5"][0]
    # Controlled S_chi.
    circuit.x(flag)
    circuit.cz(control, flag)
    circuit.x(flag)
    circuit.compose(conv.operator.inverse(), inplace=True)
    # Controlled S0 on the work qubits.
    for qubit in conv.work_qubits:
        circuit.x(qubit)
    circuit.mcp(math.pi, [control, *conv.work_qubits[:-1]], conv.work_qubits[-1])
    for qubit in conv.work_qubits:
        circuit.x(qubit)
    circuit.compose(conv.operator, inplace=True)
    # Controlled global phase -1.
    circuit.p(math.pi, control)


def build_conv_qae_circuit(
    conv: ConvCircuit, qae_bits: int
) -> tuple[QuantumCircuit, QuantumRegister]:
    """Append the parallel QAE of step S1.7 (register c8) to a conv circuit.

    Returns
    -------
    tuple
        The full circuit and the evaluation register c8.
    """
    evaluation = QuantumRegister(qae_bits, "c8")
    circuit = conv.circuit.copy()
    circuit.add_register(evaluation)
    circuit.h(evaluation)
    for bit in range(qae_bits):
        for _ in range(2**bit):
            append_controlled_grover(circuit, conv, evaluation[bit])
    circuit.append(QFTGate(qae_bits).inverse(), evaluation)
    return circuit, evaluation


def simulate_statevector(circuit: QuantumCircuit) -> Statevector:
    """Exact final state of ``circuit`` with the Aer state-vector simulator."""
    simulator = AerSimulator(method="statevector")
    # Decompose to u + cx before Aer: qiskit-aer 0.18.4 (Python 3.14, arm64)
    # segfaults in its native multiplexer instruction when a circuit contains
    # an inverted UCRYGate (needed for A^dagger in the Grover operator).
    prepared = transpile(circuit, basis_gates=["u", "cx"], optimization_level=0)
    prepared.save_statevector()
    result = simulator.run(prepared).result()
    return Statevector(result.get_statevector())


def conv_good_probabilities(conv: ConvCircuit, state: Statevector) -> np.ndarray:
    """Return ``P(c5 = 0 | x', y')`` as an ``(M', M')`` array from a simulated state."""
    regs = conv.registers
    qubits = [*regs["c1x"], *regs["c1y"], regs["c5"][0]]
    indices = [conv.circuit.find_bit(q).index for q in qubits]
    probs = state.probabilities(indices)
    bits = len(regs["c1x"])
    probs = probs.reshape(2, 2**bits, 2**bits)  # (c5, y', x')
    side = conv.conv_side
    joint_good = probs[0, :side, :side].T  # (x', y')
    return joint_good * side**2


def conv_index_violations(conv: ConvCircuit, state: Statevector, stride: int) -> int:
    """Count basis states with non-zero amplitude where ``c4 != c1 * s + c2``.

    This checks the quantum arithmetic of S1.2.
    """
    regs = conv.registers
    names = ["c1x", "c1y", "c2i", "c2j", "c4x", "c4y"]
    qubits = [q for name in names for q in regs[name]]
    indices = [conv.circuit.find_bit(q).index for q in qubits]
    probs = state.probabilities(indices)
    widths = [len(regs[name]) for name in names]
    violations = 0
    for flat_index in np.flatnonzero(probs > 1e-12):
        values, shift = [], 0
        for width in widths:
            values.append((int(flat_index) >> shift) & (2**width - 1))
            shift += width
        xp, yp, i, j, x, y = values
        if x != xp * stride + i or y != yp * stride + j:
            violations += 1
    return violations


def conv_qae_distribution(
    circuit: QuantumCircuit,
    conv: ConvCircuit,
    evaluation: QuantumRegister,
    state: Statevector,
) -> np.ndarray:
    """Return ``P(x', y', y)`` of a simulated conv QAE circuit as ``(M', M', 2^t)``."""
    regs = conv.registers
    qubits = [*regs["c1x"], *regs["c1y"], *evaluation]
    indices = [circuit.find_bit(q).index for q in qubits]
    probs = state.probabilities(indices)
    bits = len(regs["c1x"])
    probs = probs.reshape(2 ** len(evaluation), 2**bits, 2**bits)  # (y, y', x')
    side = conv.conv_side
    return np.transpose(probs[:, :side, :side], (2, 1, 0))


@dataclass
class PoolCircuit:
    """Pooling-layer circuit (S2.0-S2.4) with re-encoded conv features."""

    circuit: QuantumCircuit
    registers: dict
    pool_side: int
    quantized_features: np.ndarray


def build_pool_circuit(
    conv_features: np.ndarray, pool_size: int, pool_stride: int, feature_bits: int
) -> PoolCircuit:
    """Build the quantum average-pooling layer on a re-encoded feature map.

    Parameters
    ----------
    conv_features : numpy.ndarray
        ``(M', M')`` conv features in [-1, 1].
    pool_size : int
        N'.
    pool_stride : int
        s'.
    feature_bits : int
        Fixed-point bits of register c9 holding each re-encoded r'.

    Returns
    -------
    PoolCircuit
        Circuit, registers, M'' and the quantised features actually encoded.
    """
    conv_side = conv_features.shape[0]
    pool_side = output_side(conv_side, pool_size, pool_stride)
    pos_bits = index_bits(conv_side)
    regs = {
        "c1x": QuantumRegister(pos_bits, "c1x"),
        "c1y": QuantumRegister(pos_bits, "c1y"),
        "c9": QuantumRegister(feature_bits, "c9"),
        "p1x": QuantumRegister(index_bits(pool_side), "p1x"),
        "p1y": QuantumRegister(index_bits(pool_side), "p1y"),
        "p2i": QuantumRegister(index_bits(pool_size), "p2i"),
        "p2j": QuantumRegister(index_bits(pool_size), "p2j"),
        "p3": QuantumRegister(pool_stride.bit_length(), "p3"),
        "p4x": QuantumRegister(pos_bits, "p4x"),
        "p4y": QuantumRegister(pos_bits, "p4y"),
        "p5": QuantumRegister(1, "p5"),
        "p6": QuantumRegister(1, "p6"),
        "p7": QuantumRegister(1, "p7"),
    }
    circuit = QuantumCircuit(*regs.values(), name="pool")

    # Input |Phi> = (1/M') sum |x', y'>|r'_{x'y'}> (Eq. 15), re-encoded.
    quantized = np.zeros_like(conv_features, dtype=float)
    amplitudes = np.zeros(2 ** (2 * pos_bits + feature_bits))
    for x in range(conv_side):
        for y in range(conv_side):
            code, value = quantize_feature(conv_features[x, y], feature_bits)
            quantized[x, y] = value
            amplitudes[x + (y << pos_bits) + (code << (2 * pos_bits))] = 1 / conv_side
    circuit.append(
        StatePreparation(amplitudes), [*regs["c1x"], *regs["c1y"], *regs["c9"]]
    )

    # S2.0-S2.1: window positions, offsets, and x~' = x'' s' + i'.
    window_prep = _uniform_preparation(pool_side, len(regs["p1x"]))
    circuit.append(window_prep, regs["p1x"])
    circuit.append(window_prep, regs["p1y"])
    offset_prep = _uniform_preparation(pool_size, len(regs["p2i"]))
    circuit.append(offset_prep, regs["p2i"])
    circuit.append(offset_prep, regs["p2j"])
    _set_classical_value(circuit, regs["p3"], pool_stride)
    for bit in range(len(regs["p3"])):
        control = [regs["p3"][bit]]
        add_shifted(circuit, list(regs["p1x"]), list(regs["p4x"]), bit, control)
        add_shifted(circuit, list(regs["p1y"]), list(regs["p4y"]), bit, control)
    add_shifted(circuit, list(regs["p2i"]), list(regs["p4x"]))
    add_shifted(circuit, list(regs["p2j"]), list(regs["p4y"]))
    _set_classical_value(circuit, regs["p3"], pool_stride)

    # S2.2: p5 = |1>, then U_c (Eq. 16) sets p5 = 0 when c1 equals p4.
    p5, p6, p7 = regs["p5"][0], regs["p6"][0], regs["p7"][0]
    circuit.x(p5)
    pairs = list(zip([*regs["c1x"], *regs["c1y"]], [*regs["p4x"], *regs["p4y"]]))
    for source, target in pairs:
        circuit.cx(source, target)
    circuit.mcx([*regs["p4x"], *regs["p4y"]], p5, ctrl_state=0)
    for source, target in pairs:
        circuit.cx(source, target)

    # S2.3-S2.4: H on p6 if p5 = 0; rotate p7 by r' (from c9) if p5 p6 = 00;
    # H on p6 if p5 = 0.
    controlled_h = HGate().control(1, ctrl_state=0)
    circuit.append(controlled_h, [p5, p6])
    angles = [0.0] * 2 ** (feature_bits + 2)
    levels = 2**feature_bits - 1
    for code in range(2**feature_bits):
        angles[code] = _angle_from_amplitude(-1.0 + 2.0 * code / levels)
    circuit.append(UCRYGate(angles), [p7, *regs["c9"], p5, p6])
    circuit.append(controlled_h, [p5, p6])
    return PoolCircuit(circuit, regs, pool_side, quantized)


def pool_good_probabilities(pool: PoolCircuit, state: Statevector) -> np.ndarray:
    """Return ``P(p5 p6 = 00 | x'', y'')`` as an ``(M'', M'')`` array."""
    regs = pool.registers
    qubits = [*regs["p1x"], *regs["p1y"], regs["p5"][0], regs["p6"][0]]
    indices = [pool.circuit.find_bit(q).index for q in qubits]
    probs = state.probabilities(indices)
    bits = len(regs["p1x"])
    probs = probs.reshape(2, 2, 2**bits, 2**bits)  # (p6, p5, y'', x'')
    side = pool.pool_side
    return probs[0, 0, :side, :side].T * side**2


@dataclass
class FCCircuit:
    """Fully connected layer circuit (S3.0-S3.4) with re-encoded features."""

    circuit: QuantumCircuit
    registers: dict
    num_classes: int
    quantized_features: np.ndarray


def build_fc_circuit(
    features: np.ndarray, fc_weight: np.ndarray, feature_bits: int
) -> FCCircuit:
    """Build the quantum FC layer.

    Parameters
    ----------
    features : numpy.ndarray
        ``(Mbar, Mbar)`` pooled features in [-1, 1].
    fc_weight : numpy.ndarray
        ``(K, Mbar^2)`` weights in [-1, 1], with row-major feature order
        (``x * Mbar + y``).
    feature_bits : int
        Fixed-point bits of register f2.

    Returns
    -------
    FCCircuit
        Circuit, registers, K and the quantised features actually encoded.
    """
    side = features.shape[0]
    num_classes = fc_weight.shape[0]
    pos_bits = index_bits(side)
    class_bits = index_bits(num_classes)
    regs = {
        "f1x": QuantumRegister(pos_bits, "f1x"),
        "f1y": QuantumRegister(pos_bits, "f1y"),
        "f2": QuantumRegister(feature_bits, "f2"),
        "f3": QuantumRegister(class_bits, "f3"),
        "f4": QuantumRegister(1, "f4"),
        "f5": QuantumRegister(1, "f5"),
        "f6": QuantumRegister(1, "f6"),
    }
    circuit = QuantumCircuit(*regs.values(), name="fc")

    quantized = np.zeros_like(features, dtype=float)
    amplitudes = np.zeros(2 ** (2 * pos_bits + feature_bits))
    for x in range(side):
        for y in range(side):
            code, value = quantize_feature(features[x, y], feature_bits)
            quantized[x, y] = value
            amplitudes[x + (y << pos_bits) + (code << (2 * pos_bits))] = 1 / side
    circuit.append(
        StatePreparation(amplitudes), [*regs["f1x"], *regs["f1y"], *regs["f2"]]
    )
    # S3.0: class register in uniform superposition over the K classes.
    circuit.append(_uniform_preparation(num_classes, class_bits), regs["f3"])
    f4, f5, f6 = regs["f4"][0], regs["f5"][0], regs["f6"][0]
    circuit.h(f6)  # S3.1
    # S3.2: load w^k_{x,y} into f4 when f6 = 0.
    weight_amplitudes = {
        x + (y << pos_bits) + (k << (2 * pos_bits)): float(fc_weight[k, x * side + y])
        for k in range(num_classes)
        for x in range(side)
        for y in range(side)
    }
    _load_amplitudes(
        circuit,
        f4,
        [*regs["f1x"], *regs["f1y"], *regs["f3"]],
        weight_amplitudes,
        f6,
        "multiplexed",
    )
    # S3.3: rotate f5 by the feature value stored in f2 when f6 = 0.
    levels = 2**feature_bits - 1
    feature_amplitudes = {
        code: -1.0 + 2.0 * code / levels for code in range(2**feature_bits)
    }
    _load_amplitudes(
        circuit, f5, list(regs["f2"]), feature_amplitudes, f6, "multiplexed"
    )
    circuit.h(f6)  # S3.4
    return FCCircuit(circuit, regs, num_classes, quantized)


def fc_class_probabilities(fc: FCCircuit, state: Statevector) -> np.ndarray:
    """Return the ``(K, 2)`` distribution of ``(f3 = k, f6)`` (Eq. 32)."""
    regs = fc.registers
    qubits = [*regs["f3"], regs["f6"][0]]
    indices = [fc.circuit.find_bit(q).index for q in qubits]
    probs = state.probabilities(indices).reshape(2, 2 ** len(regs["f3"]))  # (f6, k)
    return probs[:, : fc.num_classes].T


def register_sizes(registers: dict) -> dict[str, int]:
    """Return ``{register name: qubit count}``."""
    return {name: len(reg) for name, reg in registers.items()}
