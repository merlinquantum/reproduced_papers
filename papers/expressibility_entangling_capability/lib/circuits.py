"""Circuit templates from Fig. 2 and Fig. 5 of Sim, Johnson & Aspuru-Guzik (2019).

Conventions
-----------
Qubit 0 is the top wire of every diagram in the paper and qubit ``n - 1`` the
bottom wire. A controlled gate is written ``(gate, (control, target))``; for the
symmetric CZ the order is irrelevant. Every parametrised gate (RX, RY, RZ, CRX,
CRZ) owns its own independent angle, numbered in the order the gates appear.

The diagrams are drawn for ``n = 4``. Wider circuits (Appendix A) follow the
generalisation implied by the Table I cost formulas:

- "ladder" two-qubit gates act on ``(i + 1 -> i)`` for ``i = n - 2, ..., 0``
  (circuits 2-4, 9, 10);
- "pairwise" gates act first on ``(2k + 1 -> 2k)`` and then on
  ``(2k + 2 -> 2k + 1)`` (circuits 7, 8, 11, 12, 16, 17);
- "circuit blocks" with range of control ``r`` start with control ``n - 1``,
  target ``(c + r) mod n``, and move the control to ``(c - r) mod n``; the
  block holds ``n / gcd(n, r)`` gates (circuits 13-15, 18, 19; Table I);
- "all-to-all" blocks loop over controls ``n - 1, ..., 0`` and, for each, over
  targets in descending order (circuits 5, 6).
"""

from __future__ import annotations

from dataclasses import dataclass
from math import gcd

PARAMETRISED_GATES = frozenset({"rx", "ry", "rz", "crx", "crz"})
TWO_QUBIT_GATES = frozenset({"cnot", "cz", "crx", "crz"})
FIXED_GATES = frozenset({"h", "cnot", "cz", "i"})


@dataclass(frozen=True)
class Gate:
    """One gate of a circuit.

    Parameters
    ----------
    name : str
        Lower-case gate name: ``rx``, ``ry``, ``rz``, ``h``, ``i``, ``cnot``,
        ``cz``, ``crx`` or ``crz``.
    wires : tuple of int
        ``(qubit,)`` for single-qubit gates, ``(control, target)`` otherwise.
    parameter_index : int | None
        Index into the circuit's parameter vector, ``None`` for fixed gates.
        Default value is None.
    layer : int
        Unit-layer index (1 .. L); 0 for gates outside the repeated layer, such
        as the initial RY layer of circuit 10. Default value is 0.
    """

    name: str
    wires: tuple[int, ...]
    parameter_index: int | None = None
    layer: int = 0


@dataclass(frozen=True)
class Circuit:
    """A fully unrolled circuit instance.

    Parameters
    ----------
    name : str
        Template identifier, e.g. ``"6"`` or ``"aa"``.
    n_qubits : int
        Circuit width.
    layers : int
        Number of repetitions of the unit layer.
    gates : tuple of Gate
        Gate sequence in application order.
    n_parameters : int
        Length of the parameter vector.
    """

    name: str
    n_qubits: int
    layers: int
    gates: tuple[Gate, ...]
    n_parameters: int

    @property
    def n_two_qubit_gates(self) -> int:
        """Number of two-qubit gates (Table I, middle column)."""
        return sum(1 for gate in self.gates if gate.name in TWO_QUBIT_GATES)

    @property
    def depth_drawn(self) -> int:
        """Depth counted as the paper's diagrams are drawn (Table I convention).

        Gates are streamed into time steps in application order. A gate opens a
        new step when it conflicts with the current one, where a two-qubit gate
        occupies every wire between its control and target (the drawn vertical
        line), and each unit layer starts a new step. This reproduces every
        Table I depth formula; plain as-soon-as-possible layering
        (``depth_asap``) packs non-local gates more tightly for circuits 5, 6
        and 13-15.
        """
        steps = 0
        occupied: set[int] = set()
        current_layer = None
        for gate in self.gates:
            span = set(range(min(gate.wires), max(gate.wires) + 1))
            if current_layer is None or gate.layer != current_layer or occupied & span:
                steps += 1
                occupied = set()
                current_layer = gate.layer
            occupied |= span
        return steps

    @property
    def depth_asap(self) -> int:
        """Circuit depth by as-soon-as-possible layering on the wires.

        The identity gate of the idle circuit counts as one time step, as drawn
        in Fig. 1a.
        """
        wire_depth = [0] * self.n_qubits
        for gate in self.gates:
            start = max(wire_depth[wire] for wire in gate.wires)
            for wire in gate.wires:
                wire_depth[wire] = start + 1
        return max(wire_depth) if wire_depth else 0


class _CircuitBuilder:
    """Append gates while numbering parameters in order of appearance."""

    def __init__(self, n_qubits: int) -> None:
        self.n_qubits = n_qubits
        self.gates: list[Gate] = []
        self.n_parameters = 0
        self.layer = 0

    def add(self, name: str, *wires: int) -> None:
        if name in PARAMETRISED_GATES:
            self.gates.append(Gate(name, tuple(wires), self.n_parameters, self.layer))
            self.n_parameters += 1
        elif name in FIXED_GATES:
            self.gates.append(Gate(name, tuple(wires), None, self.layer))
        else:
            raise ValueError(f"Unknown gate '{name}'")

    def rotation_layer(
        self, name: str, qubits: range | list[int] | None = None
    ) -> None:
        for qubit in range(self.n_qubits) if qubits is None else qubits:
            self.add(name, qubit)

    def ladder(self, name: str) -> None:
        for lower in range(self.n_qubits - 2, -1, -1):
            self.add(name, lower + 1, lower)

    def even_pairs(self, name: str) -> None:
        for lower in range(0, self.n_qubits - 1, 2):
            self.add(name, lower + 1, lower)

    def odd_pairs(self, name: str) -> None:
        for lower in range(1, self.n_qubits - 1, 2):
            self.add(name, lower + 1, lower)

    def circuit_block(self, name: str, range_of_control: int) -> None:
        # Schuld et al. (arXiv:1804.00633) circuit block as drawn in Fig. 2:
        # the next control is the previous target shifted back by 2r, which for
        # n = 4 gives (3->0, 2->3, 1->2, 0->1) at r = 1 and (3->2, 0->3, 1->0,
        # 2->1) at r = 3.
        n = self.n_qubits
        control = n - 1
        for _ in range(n // gcd(n, range_of_control)):
            self.add(name, control, (control + range_of_control) % n)
            control = (control - range_of_control) % n

    def all_to_all(self, name: str) -> None:
        for control in range(self.n_qubits - 1, -1, -1):
            for target in range(self.n_qubits - 1, -1, -1):
                if target != control:
                    self.add(name, control, target)


def _layer_circuit_1(builder: _CircuitBuilder) -> None:
    builder.rotation_layer("rx")
    builder.rotation_layer("rz")


def _ladder_layer(two_qubit_gate: str):
    def layer(builder: _CircuitBuilder) -> None:
        builder.rotation_layer("rx")
        builder.rotation_layer("rz")
        builder.ladder(two_qubit_gate)

    return layer


def _all_to_all_layer(two_qubit_gate: str):
    def layer(builder: _CircuitBuilder) -> None:
        builder.rotation_layer("rx")
        builder.rotation_layer("rz")
        builder.all_to_all(two_qubit_gate)
        builder.rotation_layer("rx")
        builder.rotation_layer("rz")

    return layer


def _pairwise_rx_rz_layer(two_qubit_gate: str):
    # Circuits 7 and 8: a full RX-RZ layer before each of the two pair sweeps.
    def layer(builder: _CircuitBuilder) -> None:
        builder.rotation_layer("rx")
        builder.rotation_layer("rz")
        builder.even_pairs(two_qubit_gate)
        builder.rotation_layer("rx")
        builder.rotation_layer("rz")
        builder.odd_pairs(two_qubit_gate)

    return layer


def _layer_circuit_9(builder: _CircuitBuilder) -> None:
    builder.rotation_layer("h")
    builder.ladder("cz")
    builder.rotation_layer("rx")


def _layer_circuit_10(builder: _CircuitBuilder) -> None:
    # The initial RY layer sits outside the dashed box (Table I: n + nL
    # parameters) and is added once in ``build_circuit``.
    builder.ladder("cz")
    builder.add("cz", 0, builder.n_qubits - 1)
    builder.rotation_layer("ry")


def _pairwise_ry_rz_layer(two_qubit_gate: str):
    # Circuits 11 and 12: the second RY-RZ layer only acts on the wires touched
    # by the odd pairs, i.e. qubits 1 .. n-2 (Table I: (4n - 4) L parameters).
    def layer(builder: _CircuitBuilder) -> None:
        builder.rotation_layer("ry")
        builder.rotation_layer("rz")
        builder.even_pairs(two_qubit_gate)
        middle = range(1, builder.n_qubits - 1)
        builder.rotation_layer("ry", middle)
        builder.rotation_layer("rz", middle)
        builder.odd_pairs(two_qubit_gate)

    return layer


def _two_block_layer(two_qubit_gate: str):
    # Circuits 13-15: two circuit blocks with ranges of control 1 and 3.
    def layer(builder: _CircuitBuilder) -> None:
        builder.rotation_layer("ry")
        builder.circuit_block(two_qubit_gate, 1)
        builder.rotation_layer("ry")
        builder.circuit_block(two_qubit_gate, 3)

    return layer


def _pairwise_rz_x_layer(two_qubit_gate: str):
    # Circuits 16 and 17: one RX-RZ layer, then both pair sweeps.
    def layer(builder: _CircuitBuilder) -> None:
        builder.rotation_layer("rx")
        builder.rotation_layer("rz")
        builder.even_pairs(two_qubit_gate)
        builder.odd_pairs(two_qubit_gate)

    return layer


def _one_block_layer(two_qubit_gate: str):
    # Circuits 18 and 19: one circuit block with range of control 1.
    def layer(builder: _CircuitBuilder) -> None:
        builder.rotation_layer("rx")
        builder.rotation_layer("rz")
        builder.circuit_block(two_qubit_gate, 1)

    return layer


_FIG2_LAYERS = {
    "1": _layer_circuit_1,
    "2": _ladder_layer("cnot"),
    "3": _ladder_layer("crz"),
    "4": _ladder_layer("crx"),
    "5": _all_to_all_layer("crz"),
    "6": _all_to_all_layer("crx"),
    "7": _pairwise_rx_rz_layer("crz"),
    "8": _pairwise_rx_rz_layer("crx"),
    "9": _layer_circuit_9,
    "10": _layer_circuit_10,
    "11": _pairwise_ry_rz_layer("cnot"),
    "12": _pairwise_ry_rz_layer("cz"),
    "13": _two_block_layer("crz"),
    "14": _two_block_layer("crx"),
    "15": _two_block_layer("cnot"),
    "16": _pairwise_rz_x_layer("crz"),
    "17": _pairwise_rz_x_layer("crx"),
    "18": _one_block_layer("crz"),
    "19": _one_block_layer("crx"),
}


def _fig5_block(builder: _CircuitBuilder, configuration: str) -> None:
    # Fig. 5: every configuration holds 12 CRX gates at n = 4, so the number of
    # repeated blocks is fixed by the drawing (NN: 4 x 3, CB: 3 x 4, AA: 1 x 12).
    if configuration == "nn":
        for _ in range(4):
            builder.even_pairs("crx")
            builder.odd_pairs("crx")
    elif configuration == "cb":
        for _ in range(3):
            builder.circuit_block("crx", 1)
    elif configuration == "aa":
        builder.all_to_all("crx")
    else:
        raise ValueError(f"Unknown Fig. 5 configuration '{configuration}'")


FIG2_CIRCUIT_IDS = tuple(_FIG2_LAYERS)
FIG5_CONFIGURATION_IDS = ("nn", "cb", "aa")
SINGLE_QUBIT_CIRCUIT_IDS = ("idle", "a", "b")
HAAR_SAMPLER_ID = "haar"
ALL_SAMPLER_IDS = (
    FIG2_CIRCUIT_IDS
    + FIG5_CONFIGURATION_IDS
    + SINGLE_QUBIT_CIRCUIT_IDS
    + (HAAR_SAMPLER_ID,)
)


def build_circuit(circuit_id: str, n_qubits: int, layers: int) -> Circuit:
    """Unroll a circuit template into a gate list.

    Parameters
    ----------
    circuit_id : str
        ``"1"``-``"19"`` for the Fig. 2 templates, ``"nn"``, ``"cb"``, ``"aa"``
        for the Fig. 5 configurations (``layers`` must be 1), or ``"idle"``,
        ``"a"``, ``"b"`` for the single-qubit circuits of Fig. 1a.
    n_qubits : int
        Circuit width. The Fig. 5 circuits are defined for ``n = 4`` and the
        Fig. 1 circuits for ``n = 1`` only.
    layers : int
        Number of repetitions ``L`` of the unit layer.

    Returns
    -------
    Circuit
        The unrolled circuit instance.

    Raises
    ------
    ValueError
        If the identifier is unknown or incompatible with ``n_qubits``/``layers``.
    """
    if layers < 1:
        raise ValueError(f"layers must be >= 1, got {layers}")
    builder = _CircuitBuilder(n_qubits)

    if circuit_id in _FIG2_LAYERS:
        if n_qubits < 2:
            raise ValueError(f"Circuit {circuit_id} needs at least 2 qubits")
        if circuit_id == "10":
            builder.rotation_layer("ry")
        for layer in range(1, layers + 1):
            builder.layer = layer
            _FIG2_LAYERS[circuit_id](builder)
    elif circuit_id in FIG5_CONFIGURATION_IDS:
        if n_qubits != 4 or layers != 1:
            raise ValueError("Fig. 5 circuits are defined for n = 4 and L = 1 only")
        builder.layer = 1
        builder.rotation_layer("rx")
        builder.rotation_layer("rz")
        _fig5_block(builder, circuit_id)
    elif circuit_id in SINGLE_QUBIT_CIRCUIT_IDS:
        if n_qubits != 1:
            raise ValueError("Fig. 1 circuits are defined for n = 1 only")
        for layer in range(1, layers + 1):
            builder.layer = layer
            if circuit_id == "idle":
                builder.add("i", 0)
            else:
                builder.add("h", 0)
                builder.add("rz", 0)
                if circuit_id == "b":
                    builder.add("rx", 0)
    else:
        raise ValueError(
            f"Unknown circuit id '{circuit_id}'. Known: {', '.join(ALL_SAMPLER_IDS)}"
        )

    return Circuit(
        name=circuit_id,
        n_qubits=n_qubits,
        layers=layers,
        gates=tuple(builder.gates),
        n_parameters=builder.n_parameters,
    )
