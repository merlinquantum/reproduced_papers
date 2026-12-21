"""MerLin adaptation of the Butterfly layer (photonic, not the paper's model).

This module is an *adaptation*: it maps the role of the paper's qubit
Butterfly layer onto linear optics and is kept apart from the reproduction in
``lib/models.py`` / ``lib/circuit.py``.

Mapping (README.md, "MerLin Photonic Adaptation"):

==========================  =============================================
Paper (qubits)              Here (photons)
==========================  =============================================
qubit ``i``                 optical mode ``i``
excitation ``|1>``          one photon
RBS(theta) on ``(i, j)``    beam splitter ``BS.Ry(theta)`` on modes i, j
magic state per 4 qubits    ``(|0,0,1,1> + |1,1,0,0>)/sqrt(2)`` per 4 modes
``RY(2 pi x_i)`` encoding   phase shifter ``PS(scale * x_i)`` on mode i,
                            placed after the first Butterfly layer
``<Z_i>`` readout           ``1 - 2 * occupation_i`` (threshold detection)
==========================  =============================================

A phase shifter acting directly on a Fock input state has no observable
effect, which is why the data phases follow the first layer of beam
splitters instead of preceding the circuit as in the paper.
"""

from __future__ import annotations

import itertools

import merlin as ml
import perceval as pcvl
import torch
from torch import nn

from .circuit import butterfly_layers, validate_qubit_count

INPUT_STATES = ("magic", "product")
COMPUTATION_SPACES = {
    "unbunched": ml.ComputationSpace.UNBUNCHED,
    "fock": ml.ComputationSpace.FOCK,
}
# Occupation of one four-mode block: the two terms of the paper's magic state.
BLOCK_TERMS = ((0, 0, 1, 1), (1, 1, 0, 0))


def _add_pairwise_beam_splitters(
    circuit: pcvl.Circuit, pairs: list[tuple[int, int]], first_index: int
) -> None:
    """Append one Butterfly layer: a beam splitter on every pair of modes.

    Perceval beam splitters act on neighbouring modes, so the modes are
    permuted to make every pair adjacent, and permuted back afterwards.
    """
    n_modes = circuit.m
    # position_of_mode[mode] = position after the permutation; pair k sits on
    # positions (2k, 2k + 1).
    position_of_mode = [0] * n_modes
    for pair_index, (first, second) in enumerate(pairs):
        position_of_mode[first] = 2 * pair_index
        position_of_mode[second] = 2 * pair_index + 1
    mode_at_position = [0] * n_modes
    for mode, position in enumerate(position_of_mode):
        mode_at_position[position] = mode
    is_identity = position_of_mode == list(range(n_modes))
    if not is_identity:
        circuit.add(0, pcvl.PERM(position_of_mode))
    for pair_index in range(len(pairs)):
        circuit.add(
            2 * pair_index,
            pcvl.BS.Ry(theta=pcvl.P(f"theta_{first_index + pair_index}")),
        )
    if not is_identity:
        circuit.add(0, pcvl.PERM(mode_at_position))


def photonic_butterfly_circuit(n_modes: int) -> pcvl.Circuit:
    """Build the photonic Butterfly interferometer.

    Layer 1 of beam splitters, one data phase per mode (parameters
    ``x_0 .. x_{n-1}``), then layers 2 to log2(n). Beam-splitter angles are
    the parameters ``theta_0 .. theta_{P-1}`` in layer order, with
    ``P = (n / 2) * log2(n)`` as in the paper's Butterfly.

    Parameters
    ----------
    n_modes : int
        Number of optical modes; a power of two, at least 4.

    Returns
    -------
    perceval.Circuit
        The parametrised circuit.
    """
    validate_qubit_count(n_modes)
    circuit = pcvl.Circuit(n_modes)
    parameter_index = 0
    for layer_index, pairs in enumerate(butterfly_layers(n_modes)):
        _add_pairwise_beam_splitters(circuit, pairs, parameter_index)
        parameter_index += len(pairs)
        if layer_index == 0:
            for mode in range(n_modes):
                circuit.add(mode, pcvl.PS(pcvl.P(f"x_{mode}")))
    return circuit


def photonic_input_state(n_modes: int, kind: str) -> pcvl.StateVector | list[int]:
    """Return the input state with ``n_modes / 2`` photons.

    Parameters
    ----------
    n_modes : int
        Number of optical modes; a multiple of four.
    kind : str
        ``"magic"``: every block of four modes in
        ``(|0,0,1,1> + |1,1,0,0>)/sqrt(2)`` (photonic counterpart of the
        paper's magic state). ``"product"``: the Fock state ``|0,0,1,1>`` in
        every block (ablation without the superposition).

    Returns
    -------
    perceval.StateVector | list[int]
        Superposition for ``"magic"``, occupation list for ``"product"``.
    """
    if kind not in INPUT_STATES:
        raise ValueError(f"input_state must be one of {INPUT_STATES}, got {kind!r}")
    n_blocks = n_modes // 4
    if kind == "product":
        return list(BLOCK_TERMS[0]) * n_blocks
    state = pcvl.StateVector()
    for choice in itertools.product(BLOCK_TERMS, repeat=n_blocks):
        occupation = [photons for block in choice for photons in block]
        state += pcvl.StateVector(pcvl.BasicState(occupation))
    state.normalize()
    return state


class PhotonicButterflyLayer(nn.Module):
    """Photonic Butterfly layer simulated with MerLin; maps ``n`` to ``n`` values.

    Parameters
    ----------
    n_modes : int
        Number of modes ``n`` (input and output width); ``n / 2`` photons.
    input_state : str
        ``"magic"`` or ``"product"``, see :func:`photonic_input_state`.
    computation_space : str
        ``"unbunched"`` (threshold detectors, collision-free outcomes) or
        ``"fock"`` (photon-number-resolving detectors).
    encoding_scale : float
        The phase applied on mode ``i`` is ``encoding_scale * x_i``.

    Notes
    -----
    Output ``i`` is ``1 - 2 * occupation_i``, where ``occupation_i`` is the
    per-mode expectation returned by MerLin in the chosen computation space
    (they sum to ``n / 2``). Probabilities are exact (no shot sampling) and
    gradients come from automatic differentiation of the simulator. The
    simulator runs in double precision; inputs and outputs are cast from and
    to the dtype of the surrounding network.
    """

    def __init__(
        self,
        n_modes: int,
        input_state: str,
        computation_space: str,
        encoding_scale: float,
    ) -> None:
        super().__init__()
        if computation_space not in COMPUTATION_SPACES:
            raise ValueError(
                f"computation_space must be one of {tuple(COMPUTATION_SPACES)}, "
                f"got {computation_space!r}"
            )
        self.n_modes = n_modes
        self.n_photons = n_modes // 2
        self.input_state_kind = input_state
        self.computation_space = computation_space
        self.encoding_scale = float(encoding_scale)
        self.quantum_layer = ml.QuantumLayer(
            input_size=n_modes,
            circuit=photonic_butterfly_circuit(n_modes),
            input_state=photonic_input_state(n_modes, input_state),
            n_photons=self.n_photons,
            trainable_parameters=["theta"],
            input_parameters=["x"],
            measurement_strategy=ml.MeasurementStrategy.mode_expectations(
                COMPUTATION_SPACES[computation_space]
            ),
            dtype=torch.float64,
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Return ``1 - 2 * occupation``, shape ``(batch, n_modes)``."""
        phases = self.encoding_scale * inputs.to(torch.float64)
        occupation = self.quantum_layer(phases)
        return (1.0 - 2.0 * occupation).to(inputs.dtype)


__all__ = [
    "PhotonicButterflyLayer",
    "photonic_butterfly_circuit",
    "photonic_input_state",
]
