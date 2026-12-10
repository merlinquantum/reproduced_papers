"""Circuit layouts and gates used in the paper.

Two ansatzes are implemented:

1. The *Alternating Layered Ansatz* (ALA) of Fig. 3 with m = 2 qubit blocks.
   The theorems assume each block is a local 2-design; here every block is an
   independent Haar-random U(4), an exact 2-design. Layer ``L`` (the last
   layer) is *aligned*: its blocks act on ``(0,1), (2,3), ...`` and define the
   subsystems ``S_k`` of Fig. 3(a). Layers alternate between aligned and
   offset by one qubit going backwards; offset layers omit the idle edge
   qubits (open boundaries, Fig. 3).

2. The RY-CZ autoencoder ansatz of Fig. 4 (simulations, Figs. 5-6). Verified
   against the figure: one RY on every qubit, then per layer two sublayers,
   each a column of CZ gates on neighbouring pairs followed by RY on every
   qubit in those pairs. Pairs start at qubit 0 in the first sublayer and at
   qubit 1 in the second. For n = 11, L = 2 this gives 51 parameters and
   71 gates, matching the Fig. 4 caption.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

BLOCK_SIZE = 2

CZ_MATRIX = np.diag([1.0, 1.0, 1.0, -1.0])


def ry_matrix(theta: float) -> np.ndarray:
    """Return ``R_y(theta) = exp(-i theta sigma_y / 2)`` (a real matrix)."""
    cosine, sine = np.cos(theta / 2.0), np.sin(theta / 2.0)
    return np.array([[cosine, -sine], [sine, cosine]])


def rz_matrix(theta: float) -> np.ndarray:
    """Return ``R_z(theta) = exp(-i theta sigma_z / 2)``."""
    return np.diag([np.exp(-0.5j * theta), np.exp(0.5j * theta)])


def haar_unitary(dimension: int, rng: np.random.Generator) -> np.ndarray:
    """Sample a Haar-random unitary via QR of a complex Ginibre matrix.

    The phase correction ``q * (d / |d|)`` makes the distribution exactly Haar
    (Mezzadri, Notices AMS 54, 592 (2007)).
    """
    ginibre = (
        rng.standard_normal((dimension, dimension))
        + 1j * rng.standard_normal((dimension, dimension))
    ) / np.sqrt(2.0)
    q, r = np.linalg.qr(ginibre)
    diagonal = np.diag(r)
    return q * (diagonal / np.abs(diagonal))


# --------------------------------------------------------------------------
# Alternating Layered Ansatz (theory, Fig. 3)
# --------------------------------------------------------------------------


def ala_layout(n_qubits: int, n_layers: int) -> list[list[int]]:
    """Return the first qubit of every m = 2 block, layer by layer.

    Parameters
    ----------
    n_qubits : int
        Number of qubits ``n``; must be even (``n = m * xi`` in the paper).
    n_layers : int
        Number of layers ``L``.

    Returns
    -------
    list[list[int]]
        ``layout[l - 1]`` lists the first qubit ``q`` of each block
        ``W_{k l}`` acting on ``(q, q + 1)`` in layer ``l`` (1-indexed in the
        paper). The last layer is aligned.

    Raises
    ------
    ValueError
        If ``n_qubits`` is odd or smaller than 2, or ``n_layers < 1``.
    """
    if n_qubits < 2 or n_qubits % BLOCK_SIZE:
        raise ValueError(f"ALA needs an even n >= 2 (n = m xi, m = 2), got {n_qubits}")
    if n_layers < 1:
        raise ValueError(f"ALA needs at least one layer, got {n_layers}")
    layout = []
    for layer in range(1, n_layers + 1):
        aligned = (n_layers - layer) % 2 == 0
        start = 0 if aligned else 1
        layout.append(list(range(start, n_qubits - 1, BLOCK_SIZE)))
    return layout


def is_aligned_layer(layer: int, n_layers: int) -> bool:
    """True if 1-indexed ``layer`` acts on the subsystems ``S_k``."""
    return (n_layers - layer) % 2 == 0


@dataclass(frozen=True)
class BlockTarget:
    """Location of the block ``W`` that contains the differentiated parameter.

    Attributes
    ----------
    layer : int
        1-indexed layer ``l``.
    first_qubit : int
        First qubit of the block; the block acts on ``(first_qubit, first_qubit + 1)``.
    """

    layer: int
    first_qubit: int


def select_target_block(
    n_qubits: int, n_layers: int, layer_rule: str | int, position_rule: str
) -> BlockTarget:
    """Choose the block ``W`` whose parameter is differentiated.

    Parameters
    ----------
    n_qubits, n_layers : int
        ALA size.
    layer_rule : str or int
        ``"first"`` (l = 1), ``"last"`` (l = L) or an explicit 1-indexed layer.
    position_rule : str
        ``"middle"``: the block whose first qubit is closest to ``n / 2 - 1``;
        ``"top"``: the first block of the layer.
    """
    layout = ala_layout(n_qubits, n_layers)
    if layer_rule == "first":
        layer = 1
    elif layer_rule == "last":
        layer = n_layers
    elif isinstance(layer_rule, int) and 1 <= layer_rule <= n_layers:
        layer = layer_rule
    else:
        raise ValueError(f"Invalid target layer rule {layer_rule!r} for L = {n_layers}")
    starts = layout[layer - 1]
    if not starts:
        raise ValueError(f"Layer {layer} has no blocks for n = {n_qubits}")
    if position_rule == "middle":
        centre = n_qubits / 2 - 1
        first_qubit = min(starts, key=lambda q: (abs(q - centre), q))
    elif position_rule == "top":
        first_qubit = starts[0]
    else:
        raise ValueError(f"Invalid target position rule {position_rule!r}")
    return BlockTarget(layer=layer, first_qubit=first_qubit)


def forward_light_cone(n_qubits: int, n_layers: int, target: BlockTarget) -> set[int]:
    """Qubits causally connected to the outputs of ``W`` at the circuit output."""
    layout = ala_layout(n_qubits, n_layers)
    cone = {target.first_qubit, target.first_qubit + 1}
    for layer in range(target.layer + 1, n_layers + 1):
        for start in layout[layer - 1]:
            block = {start, start + 1}
            if block & cone:
                cone |= block
    return cone


def backward_light_cone(n_qubits: int, n_layers: int, target: BlockTarget) -> set[int]:
    """Input qubits causally connected to the inputs of ``W``."""
    layout = ala_layout(n_qubits, n_layers)
    cone = {target.first_qubit, target.first_qubit + 1}
    for layer in range(target.layer - 1, 0, -1):
        for start in layout[layer - 1]:
            block = {start, start + 1}
            if block & cone:
                cone |= block
    return cone


# --------------------------------------------------------------------------
# RY-CZ autoencoder ansatz (numerics, Fig. 4)
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Operation:
    """One gate of the RY-CZ ansatz.

    Attributes
    ----------
    kind : str
        ``"ry"`` or ``"cz"``.
    qubit : int
        Target qubit for ``"ry"``; first qubit of the pair ``(q, q+1)`` for ``"cz"``.
    parameter_index : int
        Index into the parameter vector for ``"ry"``; ``-1`` for ``"cz"``.
    """

    kind: str
    qubit: int
    parameter_index: int = -1


def ryc_operations(n_qubits: int, n_layers: int) -> list[Operation]:
    """Gate list of the Fig. 4 ansatz in application order.

    Parameters
    ----------
    n_qubits : int
        Total qubits ``n_A + n_B``.
    n_layers : int
        Number of layers ``L``.
    """
    if n_qubits < 2 or n_layers < 1:
        raise ValueError(
            f"RY-CZ ansatz needs n >= 2 and L >= 1, got {n_qubits}, {n_layers}"
        )
    operations: list[Operation] = []
    parameter_index = 0
    for qubit in range(n_qubits):
        operations.append(Operation("ry", qubit, parameter_index))
        parameter_index += 1
    for _layer in range(n_layers):
        for offset in (0, 1):
            pair_starts = list(range(offset, n_qubits - 1, 2))
            for start in pair_starts:
                operations.append(Operation("cz", start))
            for start in pair_starts:
                for qubit in (start, start + 1):
                    operations.append(Operation("ry", qubit, parameter_index))
                    parameter_index += 1
    return operations


def ryc_parameter_count(n_qubits: int, n_layers: int) -> int:
    """Number of RY angles in the Fig. 4 ansatz."""
    return sum(op.kind == "ry" for op in ryc_operations(n_qubits, n_layers))


def apply_ryc(simulator, operations: list[Operation], parameters: np.ndarray) -> None:
    """Apply the RY-CZ ansatz in place to a statevector or MPS simulator."""
    for operation in operations:
        if operation.kind == "ry":
            simulator.apply_single(
                ry_matrix(parameters[operation.parameter_index]), operation.qubit
            )
        else:
            simulator.apply_two(CZ_MATRIX, operation.qubit)
