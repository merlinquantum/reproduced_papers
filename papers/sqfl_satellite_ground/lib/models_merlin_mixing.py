"""Pair-mixing variant of the MerLin dual-rail sQNN (Phase 4 amendment).

An ADAPTATION, not the paper's model, and a variant of ``lib.models_merlin``
(LOG.md, Phase 4 amendment adding this variant). It keeps the qubit-to-pair
mapping, the photon number, the parameter groups and their sizes (pole 2,
angle 80), and changes three things, borrowed from the photonic model of
``papers/slimqfl_pole_angle``:

- encoder: each pair's pixels enter two at a time, one data phase on each mode
  of the pair, between 50:50 beam splitters (``BS, PS|PS, BS, PS|PS, BS``);
- angle group: a schedule of trainable MZI blocks (``BS, PS(a), BS, PS(b)``),
  either *intra* (one MZI per pair, on modes ``(2q, 2q+1)``) or *cross* (one
  MZI between neighbouring pairs, on modes ``(2q+1, 2q+2)``). The cross blocks
  replace the fixed 50:50 couplers of ``DualRailSQNN``, so the optimiser
  controls how photons move between pairs;
- pole group: on every pair, ``PS(azimuth)`` on mode ``2q`` followed by
  ``BS.Ry(polar)``. For one photon in the pair the readout
  ``<n_2q> - <n_2q+1>`` is then the expectation of ``U^dag Z U`` with
  ``U = Ry(polar) diag(e^{i azimuth}, 1)``, a Pauli observable along a unit
  Bloch axis whose z component is ``cos(polar)``. At ``(0, 0)`` it is ``Z``.

The default detector for this variant is photon-number resolving
(``computation_space = "fock"``): no postselection, every event is kept.
"""

from __future__ import annotations

import merlin as ml
import perceval as pcvl
import torch

from .models_merlin import DualRailSQNN

ANGLE_BLOCK_KINDS = ("intra", "cross")


def angle_phase_count(num_qubits: int, angle_blocks: list[str]) -> int:
    """Return the number of angle phases of a block schedule (2 per MZI)."""
    mzis_per_block = {"intra": num_qubits, "cross": num_qubits - 1}
    return sum(2 * mzis_per_block[kind] for kind in angle_blocks)


def _add_mzi(circuit: pcvl.Circuit, mode: int, first: str, second: str) -> None:
    circuit.add(mode, pcvl.BS())
    circuit.add(mode, pcvl.PS(pcvl.P(first)))
    circuit.add(mode, pcvl.BS())
    circuit.add(mode, pcvl.PS(pcvl.P(second)))


def build_pair_mixing_circuit(
    num_qubits: int, pixels_per_qubit: int, angle_blocks: list[str]
) -> pcvl.Circuit:
    """Return the Perceval circuit with named phase parameters.

    Parameter names: ``px..`` data phases (pair-major), ``an...`` angle phases
    in schedule order, ``poA{q}`` pole azimuth and ``poB{q}`` pole polar angle
    of pair ``q``.
    """
    circuit = pcvl.Circuit(2 * num_qubits)
    for qubit in range(num_qubits):
        top = 2 * qubit
        for stage in range(pixels_per_qubit // 2):
            pixel = qubit * pixels_per_qubit + 2 * stage
            circuit.add(top, pcvl.BS())
            circuit.add(top, pcvl.PS(pcvl.P(f"px{pixel:02d}")))
            circuit.add(top + 1, pcvl.PS(pcvl.P(f"px{pixel + 1:02d}")))
        circuit.add(top, pcvl.BS())
    index = 0
    for kind in angle_blocks:
        modes = (
            [2 * q for q in range(num_qubits)]
            if kind == "intra"
            else [2 * q + 1 for q in range(num_qubits - 1)]
        )
        for mode in modes:
            _add_mzi(circuit, mode, f"an{index:03d}", f"an{index + 1:03d}")
            index += 2
    for qubit in range(num_qubits):
        circuit.add(2 * qubit, pcvl.PS(pcvl.P(f"poA{qubit}")))
        circuit.add(2 * qubit, pcvl.BS.Ry(theta=pcvl.P(f"poB{qubit}")))
    return circuit


class PairMixingSQNN(DualRailSQNN):
    """Dual-rail sQNN with trainable inter-pair MZIs and a ``BS.Ry`` pole.

    Same group interface as ``DualRailSQNN``: ``pole`` (2 phases, message 1)
    and ``angle`` (message 2, size set by ``angle_blocks``).

    Parameters
    ----------
    num_qubits : int
        Dual-rail qubits (mode pairs); photons = qubits.
    angle_blocks : list of str
        Schedule of ``"intra"`` and ``"cross"`` MZI blocks.
    num_features : int
        Input pixels; each pair takes an even number of them.
    num_classes : int
        Number of classes, at most ``num_qubits``.
    beta : float
        Logit scale (softmax temperature of Eq. 12).
    pole_trainable : bool
        If False the pole stays at ``pole_init``.
    pole_init : list of float
        Initial ``(polar, azimuth)``; ``(0, 0)`` reads every pair along Z.
    angle_init_scale : float
        Angle phases start from ``U[0, angle_init_scale)``.
    encoding_scale : float
        Pixel ``x`` in ``[0, 1]`` becomes the phase ``encoding_scale * x``.
    computation_space : str
        ``"fock"`` (photon-number-resolving, the variant's default) or
        ``"unbunched"``.
    dtype : torch.dtype
        Real simulation dtype.

    Raises
    ------
    ValueError
        If the configuration is inconsistent.
    """

    def __init__(
        self, num_qubits: int, angle_blocks: list[str], num_features: int, **kwargs
    ):
        unknown = sorted(set(angle_blocks) - set(ANGLE_BLOCK_KINDS))
        if unknown or not angle_blocks:
            raise ValueError(
                f"angle_blocks must be a non-empty list of {ANGLE_BLOCK_KINDS}; got {angle_blocks}"
            )
        if num_features % (2 * num_qubits):
            raise ValueError(
                f"{num_features} features do not split into pixel pairs over {num_qubits} pairs"
            )
        self.angle_blocks = list(angle_blocks)
        super().__init__(
            num_qubits=num_qubits,
            num_layers=len(angle_blocks),
            num_features=num_features,
            **kwargs,
        )

    def _build_layer(self, space) -> ml.QuantumLayer:
        return ml.QuantumLayer(
            circuit=build_pair_mixing_circuit(
                self.num_qubits, self.num_features // self.num_qubits, self.angle_blocks
            ),
            n_photons=self.num_qubits,
            input_state=list(self.input_state),
            trainable_parameters=[],
            input_parameters=["px", "an", "poA", "poB"],
            measurement_strategy=ml.MeasurementStrategy.probs(computation_space=space),
            dtype=self.dtype,
        )

    def group_sizes(self) -> dict[str, int]:
        """Return the parameter count of each group."""
        return {
            "pole": 2,
            "angle": angle_phase_count(self.num_qubits, self.angle_blocks),
        }

    def _probabilities(
        self, layer: ml.QuantumLayer, parameters, features
    ) -> torch.Tensor:
        layer.to(features.device)
        batch = features.shape[0]
        pole = parameters["pole"]
        # One shared Bloch axis for all readout pairs, as in the gate sQNN.
        polar = pole[0].expand(batch, self.num_qubits)
        azimuth = pole[1].expand(batch, self.num_qubits)
        return layer(
            self.encoding_scale * features.to(self.dtype),
            parameters["angle"].expand(batch, -1),
            azimuth,
            polar,
        )
