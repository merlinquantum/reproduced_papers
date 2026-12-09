"""Photonic (MerLin) adaptation of the sQNN. An adaptation, not the paper's model.

Mapping (LOG.md, Phase 4 Photonic Assessment and Adaptation Plan):

- qubit ``q`` is the dual-rail mode pair ``(2q, 2q+1)``; 4 photons in 8 modes,
  input ``|1,0,1,0,1,0,1,0>``;
- encoder: on each pair, the pair's pixels enter as data phases on mode ``2q``,
  each preceded by a 50:50 beam splitter (dual-rail counterpart of the RX/RY
  encoding);
- angle group (message 2): ``num_layers`` layers of one MZI per pair
  (``BS, PS(a), BS, PS(b)``: 2 phases per pair, 8 per layer, 80 for 10 layers)
  followed by fixed 50:50 beam splitters between neighbouring pairs on modes
  (1,2), (3,4), (5,6): the counterpart of the CNOT ring (a chain, because
  modes 7 and 0 are not adjacent);
- pole group (message 1): one readout rotation applied with the *same* two
  phases on every pair, ``PS(azimuth), BS, PS(pi + polar), BS, PS(pi)`` on
  mode ``2q``. At ``(polar, azimuth) = (0, 0)`` this block is the identity
  (Perceval convention), so the untrained model reads every pair in its
  computational basis, as the gate sQNN starts on the z-axis;
- class ``c`` logit: ``beta * (<n_2c> - <n_2c+1>)``, the photonic counterpart
  of ``beta <n . sigma>`` on qubit ``c``. With photons bunching across pairs
  this is a photon-number difference, not exactly a Pauli expectation.

All phases are MerLin *input* parameters, so the federated loop keeps owning
one flat tensor per group, exactly as for ``lib.models.SlimmableQNN``.
"""

from __future__ import annotations

import math

import merlin as ml
import perceval as pcvl
import torch
import torch.nn.functional as functional

COMPUTATION_SPACES = {
    "unbunched": ml.ComputationSpace.UNBUNCHED,
    "fock": ml.ComputationSpace.FOCK,
}
DETECTOR_MODELS = {"unbunched": "threshold", "fock": "photon-number-resolving"}


def build_dual_rail_circuit(
    num_qubits: int, num_layers: int, pixels_per_qubit: int
) -> pcvl.Circuit:
    """Return the Perceval circuit with named phase parameters.

    Parameter names: ``px..`` data phases (pair-major), ``an..`` angle phases
    (layer, pair, 2), ``poA{q}`` pole azimuth and ``poB{q}`` pole polar phase
    of pair ``q``.
    """
    num_modes = 2 * num_qubits
    circuit = pcvl.Circuit(num_modes)
    for qubit in range(num_qubits):
        for pixel in range(pixels_per_qubit):
            circuit.add(2 * qubit, pcvl.BS())
            circuit.add(
                2 * qubit, pcvl.PS(pcvl.P(f"px{qubit * pixels_per_qubit + pixel:02d}"))
            )
    index = 0
    for _ in range(num_layers):
        for qubit in range(num_qubits):
            circuit.add(2 * qubit, pcvl.BS())
            circuit.add(2 * qubit, pcvl.PS(pcvl.P(f"an{index:03d}")))
            circuit.add(2 * qubit, pcvl.BS())
            circuit.add(2 * qubit, pcvl.PS(pcvl.P(f"an{index + 1:03d}")))
            index += 2
        for qubit in range(num_qubits - 1):
            circuit.add(2 * qubit + 1, pcvl.BS())
    for qubit in range(num_qubits):
        circuit.add(2 * qubit, pcvl.PS(pcvl.P(f"poA{qubit}")))
        circuit.add(2 * qubit, pcvl.BS())
        circuit.add(2 * qubit, pcvl.PS(pcvl.P(f"poB{qubit}")))
        circuit.add(2 * qubit, pcvl.BS())
        circuit.add(2 * qubit, pcvl.PS(math.pi))
    return circuit


class DualRailSQNN:
    """MerLin dual-rail sQNN with the group interface of ``SlimmableQNN``.

    Groups, in transmission order: ``pole`` (2 phases, message 1) and
    ``angle`` (``2 * num_qubits * num_layers`` phases, message 2).

    Parameters
    ----------
    num_qubits : int
        Dual-rail qubits (mode pairs); photons = qubits.
    num_layers : int
        Angle layers; 10 gives 80 angle phases.
    num_features : int
        Input pixels, split evenly over the pairs.
    num_classes : int
        Number of classes, at most ``num_qubits``.
    beta : float
        Logit scale (softmax temperature of Eq. 12).
    pole_trainable : bool
        If False the pole stays at ``pole_init``.
    pole_init : list of float
        Initial ``(polar, azimuth)`` phases; ``(0, 0)`` is the identity readout.
    angle_init_scale : float
        Angle phases start from ``U[0, angle_init_scale)``.
    encoding_scale : float
        Pixel ``x`` in ``[0, 1]`` becomes the phase ``encoding_scale * x``.
    computation_space : str
        ``"unbunched"`` (threshold detection, collision-free postselection,
        renormalised) or ``"fock"`` (photon-number-resolving).
    dtype : torch.dtype
        Real simulation dtype.

    Raises
    ------
    ValueError
        If the configuration is inconsistent.
    """

    groups = ("pole", "angle")

    def __init__(
        self,
        num_qubits: int,
        num_layers: int,
        num_features: int,
        num_classes: int,
        beta: float,
        pole_trainable: bool,
        pole_init: list[float],
        angle_init_scale: float,
        encoding_scale: float,
        computation_space: str,
        dtype: torch.dtype,
    ):
        if num_classes > num_qubits:
            raise ValueError(f"{num_classes} classes need at least {num_classes} pairs")
        if num_features % num_qubits:
            raise ValueError(
                f"{num_features} features do not split evenly over {num_qubits} pairs"
            )
        if computation_space not in COMPUTATION_SPACES:
            raise ValueError(
                f"Unknown computation_space '{computation_space}'; use {list(COMPUTATION_SPACES)}"
            )
        if len(pole_init) != 2:
            raise ValueError("pole_init must hold (polar, azimuth)")
        self.num_qubits = num_qubits
        self.num_modes = 2 * num_qubits
        self.num_layers = num_layers
        self.num_features = num_features
        self.num_classes = num_classes
        self.beta = beta
        self.pole_trainable = pole_trainable
        self.pole_init = list(pole_init)
        self.angle_init_scale = angle_init_scale
        self.encoding_scale = encoding_scale
        self.computation_space_name = computation_space
        self.detector_model = DETECTOR_MODELS[computation_space]
        self.dtype = dtype
        self.input_state = [1, 0] * num_qubits
        self.layer = self._build_layer(COMPUTATION_SPACES[computation_space])
        keys = torch.tensor(self.layer.output_keys, dtype=dtype)
        if keys.shape[1] != self.num_modes or not torch.all(
            keys.sum(dim=1) == num_qubits
        ):
            raise RuntimeError(
                f"Unexpected MerLin output keys of shape {tuple(keys.shape)}"
            )
        # Photon number per mode for every outcome, shape (outcomes, modes).
        self._occupation = keys

    def _build_layer(self, space) -> ml.QuantumLayer:
        return ml.QuantumLayer(
            circuit=build_dual_rail_circuit(
                self.num_qubits, self.num_layers, self.num_features // self.num_qubits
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
        return {"pole": 2, "angle": 2 * self.num_qubits * self.num_layers}

    def trainable_groups(self) -> tuple[str, ...]:
        """Return the groups that local training may update."""
        return self.groups if self.pole_trainable else ("angle",)

    def init_parameters(self, generator: torch.Generator) -> dict[str, torch.Tensor]:
        """Draw the initial global parameters (same scheme as the gate sQNN)."""
        angle = torch.rand(
            self.group_sizes()["angle"], generator=generator, dtype=self.dtype
        )
        return {
            "pole": torch.tensor(self.pole_init, dtype=self.dtype),
            "angle": angle * self.angle_init_scale,
        }

    def _probabilities(
        self, layer: ml.QuantumLayer, parameters, features
    ) -> torch.Tensor:
        layer.to(features.device)
        batch = features.shape[0]
        pole = parameters["pole"]
        # The two pole phases are shared by every pair: one Bloch axis for all
        # readout qubits, as in the gate sQNN.
        polar = (math.pi + pole[0]).expand(batch, self.num_qubits)
        azimuth = pole[1].expand(batch, self.num_qubits)
        return layer(
            self.encoding_scale * features.to(self.dtype),
            parameters["angle"].expand(batch, -1),
            azimuth,
            polar,
        )

    def logits(
        self, parameters: dict[str, torch.Tensor], features: torch.Tensor
    ) -> torch.Tensor:
        """Return ``beta * (<n_2c> - <n_2c+1>)`` for ``c < num_classes``, shape ``(B, C)``."""
        probabilities = self._probabilities(self.layer, parameters, features)
        occupation = probabilities @ self._occupation.to(probabilities.device)
        difference = occupation[:, 0::2] - occupation[:, 1::2]
        return self.beta * difference[:, : self.num_classes]

    def training_loss(self, parameters, features, labels) -> torch.Tensor:
        """Cross-entropy of the full model (Algorithm 1)."""
        return functional.cross_entropy(self.logits(parameters, features), labels)

    def collision_free_fraction(self, parameters, features) -> torch.Tensor:
        """Per-sample probability that no two photons share a mode (FOCK simulation).

        This is the share of events kept by threshold detection with
        collision-free postselection; it is reported for the UNBUNCHED runs.
        """
        if not hasattr(self, "_fock_layer"):
            self._fock_layer = self._build_layer(ml.ComputationSpace.FOCK)
            keys = torch.tensor(self._fock_layer.output_keys)
            self._collision_free = (keys <= 1).all(dim=1)
        probabilities = self._probabilities(self._fock_layer, parameters, features)
        return probabilities[:, self._collision_free.to(probabilities.device)].sum(
            dim=1
        )
