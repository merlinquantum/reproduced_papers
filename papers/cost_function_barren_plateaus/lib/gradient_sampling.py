"""Exact gradient samples on the Haar-block Alternating Layered Ansatz (Theorems 1-2).

For every sample all blocks are independent Haar U(4) unitaries. The block
``W`` that holds the differentiated parameter is ``W = W_A R(theta) W_B``
(Eq. 8) with independent Haar ``W_A``, ``W_B`` and
``R(theta) = exp(-i theta (sigma_z (x) 1) / 2)`` on the block's first qubit,
so both ``W_A`` and ``W_B`` are exact 2-designs as the theorems require.
Haar invariance makes the distribution of the gradient independent of
``theta``, so it is evaluated at ``theta = 0`` with the exact shift rule
``dC = [C(+pi/2) - C(-pi/2)] / 2``.

Global cost ``C_G = 1 - |<0|V|0>|^2`` and local cost
``C_L = 1 - (1/n) sum_j P(q_j = 0)`` are evaluated on the same two circuits,
so their gradients are paired samples.
"""

from __future__ import annotations

import numpy as np

from .ansatz import BlockTarget, ala_layout, haar_unitary, rz_matrix
from .simulators import make_simulator


def _run_circuit(
    n_qubits: int,
    layout: list[list[int]],
    unitaries: dict[tuple[int, int], np.ndarray],
    target: BlockTarget,
    target_parts: tuple[np.ndarray, np.ndarray],
    rotation_angle: float,
    backend: str,
):
    simulator = make_simulator(backend, [0] * n_qubits, np.complex128)
    block_after, block_before = target_parts
    rotation = np.kron(rz_matrix(rotation_angle), np.eye(2))
    for layer_index, starts in enumerate(layout, start=1):
        for start in starts:
            if layer_index == target.layer and start == target.first_qubit:
                gate = block_after @ rotation @ block_before
            else:
                gate = unitaries[(layer_index, start)]
            simulator.apply_two(gate, start)
    return simulator


def haar_ala_gradient_pair(
    n_qubits: int,
    n_layers: int,
    target: BlockTarget,
    backend: str,
    rng: np.random.Generator,
) -> tuple[float, float]:
    """Draw one random circuit and return ``(dC_G, dC_L)`` at the target parameter.

    Parameters
    ----------
    n_qubits, n_layers : int
        ALA size (n even, m = 2).
    target : BlockTarget
        Block containing the differentiated parameter.
    backend : str
        ``"statevector"`` or ``"mps"``.
    rng : numpy.random.Generator
        Source of the Haar unitaries.
    """
    layout = ala_layout(n_qubits, n_layers)
    unitaries = {
        (layer_index, start): haar_unitary(4, rng)
        for layer_index, starts in enumerate(layout, start=1)
        for start in starts
    }
    target_parts = (haar_unitary(4, rng), haar_unitary(4, rng))
    fidelities, zero_fractions = {}, {}
    for sign in (+1, -1):
        simulator = _run_circuit(
            n_qubits,
            layout,
            unitaries,
            target,
            target_parts,
            sign * np.pi / 2.0,
            backend,
        )
        fidelities[sign] = abs(simulator.zero_amplitude()) ** 2
        zero_fractions[sign] = float(np.mean(simulator.zero_probabilities()))
    global_gradient = -0.5 * (fidelities[+1] - fidelities[-1])
    local_gradient = -0.5 * (zero_fractions[+1] - zero_fractions[-1])
    return float(global_gradient), float(local_gradient)
