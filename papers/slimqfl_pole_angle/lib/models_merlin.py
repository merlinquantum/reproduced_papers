"""Photonic (MerLin) adaptation of the QSNN. Not the paper's model.

Mapping M2 of the Phase 4 plan (LOG.md): ``m`` = 8 modes, ``n`` = 4 photons,
input ``|1,0,1,0,1,0,1,0>``. Mode pair ``q = (2q, 2q+1)`` carries one photon and
plays the role of qubit ``q`` (image row ``q``, class ``q``).

* Encoder (fixed, data-driven): 50:50 beam splitters on every pair, phases
  ``pi * x`` for pixels 0 and 1 of each row on modes ``2q`` and ``2q+1``, beam
  splitters on every pair, phases for pixels 2 and 3, beam splitters on every
  pair. All optics are pair-local, so the encoded state is a product of four
  dual-rail "qubits", each rotated by its image row (as the gate encoder).
* Processing (``angle`` group, 36 phases as in the gate model): two brickwork
  MZI layers (pairs (0,1), (2,3), (4,5), (6,7), then (1,2), (3,4), (5,6); each
  MZI is ``BS, PS(phi), BS, PS(phi')``) and one phase per mode. The MZIs between
  neighbouring pairs mix image rows, the counterpart of the CNOT ring.
* Trainable measurement (``pole`` group, 4): one ``BS.Ry(theta_q)`` per pair
  right before detection. ``theta = 0`` is the identity, i.e. the default
  readout ``n_2q - n_2q+1`` (the dual-rail Z). For one photon in the pair the
  measured observable is ``cos(theta) Z - sin(theta) X`` (paper Eq. 14,
  ``tests/test_merlin.py``).

Class logits are ``w * (<n_2q> - <n_2q+1>)``. With photon-number-resolving
detection the state is kept in the full Fock space (330 states, no
post-selection). Every phase is passed to MerLin as a per-sample *input*
parameter, so each federated device can use its own parameters in one batched
call (pattern from ``papers/qfl_entangled_superposition/lib/model_merlin.py``).
"""

from __future__ import annotations

import math

import merlin as ml
import perceval as pcvl
import torch

NUM_MODES = 8
NUM_PHOTONS = 4
NUM_PAIRS = NUM_MODES // 2
INPUT_STATE = (1, 0, 1, 0, 1, 0, 1, 0)
NUM_PIXELS = 16
NUM_ANGLE_PHASES = 36
MZI_LAYERS = 2


def _pair_beam_splitters(circuit: pcvl.Circuit) -> None:
    for pair in range(NUM_PAIRS):
        circuit.add(2 * pair, pcvl.BS())


# Stage 1 puts pixels 4q and 4q+1 of row q on modes 2q and 2q+1; stage 2 puts
# pixels 4q+2 and 4q+3 there. ENCODER_PIXEL_ORDER[k] is the pixel driving the
# k-th encoder phase; phases are named px00..px15 in circuit order, so name
# order and circuit order agree whichever one MerLin uses.
ENCODER_PIXEL_ORDER = tuple(
    4 * pair + 2 * stage + offset
    for stage in range(2)
    for pair in range(NUM_PAIRS)
    for offset in range(2)
)


def _add_encoder(circuit: pcvl.Circuit) -> None:
    """Pair-local encoder; the pixels of image row ``q`` act on pair ``q``."""
    _pair_beam_splitters(circuit)
    phase_index = 0
    for _stage in range(2):
        for pair in range(NUM_PAIRS):
            for offset in range(2):
                circuit.add(2 * pair + offset, pcvl.PS(pcvl.P(f"px{phase_index:02d}")))
                phase_index += 1
        _pair_beam_splitters(circuit)


def _add_processing(circuit: pcvl.Circuit) -> None:
    """36 trainable phases: two brickwork MZI layers and one phase per mode."""
    index = 0

    def phase(mode: int) -> None:
        nonlocal index
        circuit.add(mode, pcvl.PS(pcvl.P(f"an{index:02d}")))
        index += 1

    for _layer in range(MZI_LAYERS):
        for first_mode in (0, 1):
            for mode in range(first_mode, NUM_MODES - 1, 2):
                circuit.add(mode, pcvl.BS())
                phase(mode)
                circuit.add(mode, pcvl.BS())
                phase(mode)
    for mode in range(NUM_MODES):
        phase(mode)
    if index != NUM_ANGLE_PHASES:
        raise RuntimeError(f"Processing mesh has {index} phases, expected 36")


def _add_pole_readout(circuit: pcvl.Circuit) -> None:
    for pair in range(NUM_PAIRS):
        circuit.add(2 * pair, pcvl.BS.Ry(theta=pcvl.P(f"po{pair}")))


def build_circuit() -> pcvl.Circuit:
    """Perceval circuit: encoder, processing mesh, trainable readout."""
    circuit = pcvl.Circuit(NUM_MODES)
    _add_encoder(circuit)
    _add_processing(circuit)
    _add_pole_readout(circuit)
    return circuit


class PhotonicQSNN:
    """Device-batched photonic QSNN with the interface of :class:`lib.models.QSNN`.

    Parameters
    ----------
    num_classes : int
        Classes read from pairs ``0..C-1`` (at most 4).
    observable_scale : float
        ``w`` of Table 2: logits = w * (<n_2q> - <n_2q+1>).
    encoding_scale : float
        Pixel ``x`` becomes the phase ``encoding_scale * x``.
    dtype : torch.dtype
        Real simulation dtype.
    """

    group_names = ("pole", "angle")

    def __init__(self, num_classes, observable_scale, encoding_scale, dtype):
        if num_classes > NUM_PAIRS:
            raise ValueError("One mode pair per class is required")
        self.num_classes = num_classes
        self.observable_scale = observable_scale
        self.encoding_scale = encoding_scale
        self.dtype = dtype
        self.computation_space = ml.ComputationSpace.FOCK
        self.layer = ml.QuantumLayer(
            circuit=build_circuit(),
            n_photons=NUM_PHOTONS,
            input_state=list(INPUT_STATE),
            trainable_parameters=[],
            input_parameters=["px", "an", "po"],
            measurement_strategy=ml.MeasurementStrategy.amplitudes(
                computation_space=self.computation_space
            ),
            dtype=dtype,
        )
        keys = torch.tensor(self.layer.output_keys, dtype=dtype)
        if keys.shape[1] != NUM_MODES or not torch.all(keys.sum(dim=1) == NUM_PHOTONS):
            raise RuntimeError(f"Unexpected MerLin output keys of shape {keys.shape}")
        # Readout matrix (Fock states, pairs): n_2q - n_2q+1 of every basis state.
        self.pair_difference = keys[:, 0::2] - keys[:, 1::2]

    def group_shapes(self) -> dict[str, tuple[int, ...]]:
        """Per-device shape of every parameter group."""
        return {"pole": (NUM_PAIRS,), "angle": (NUM_ANGLE_PHASES,)}

    def init_parameters(
        self, generator: torch.Generator, init_cfg: dict
    ) -> dict[str, torch.Tensor]:
        """Phases U(-pi, pi) and poles ``init_cfg['pole_init']`` (as the gate QSNN)."""
        angle = (
            torch.rand(NUM_ANGLE_PHASES, generator=generator, dtype=torch.float64) * 2
            - 1
        ) * math.pi
        pole = torch.full(
            (NUM_PAIRS,), float(init_cfg["pole_init"]), dtype=torch.float64
        )
        return {"pole": pole.to(self.dtype), "angle": angle.to(self.dtype)}

    def amplitudes(
        self, params: dict[str, torch.Tensor], features: torch.Tensor
    ) -> torch.Tensor:
        """Fock amplitudes ``(devices, batch, 330)`` for features ``(devices, batch, 16)``."""
        devices, batch, num_features = features.shape
        if num_features != NUM_PIXELS:
            raise ValueError(f"Expected {NUM_PIXELS} features, got {num_features}")
        pixel_order = torch.tensor(ENCODER_PIXEL_ORDER, device=features.device)
        pixels = (self.encoding_scale * features[..., pixel_order]).reshape(
            devices * batch, NUM_PIXELS
        )
        angle = params["angle"].unsqueeze(1).expand(devices, batch, NUM_ANGLE_PHASES)
        pole = params["pole"].unsqueeze(1).expand(devices, batch, NUM_PAIRS)
        amplitudes = self.layer(
            pixels.to(self.dtype),
            angle.reshape(devices * batch, NUM_ANGLE_PHASES),
            pole.reshape(devices * batch, NUM_PAIRS),
        )
        return amplitudes.reshape(devices, batch, -1)

    def logits(
        self, params: dict[str, torch.Tensor], features: torch.Tensor
    ) -> torch.Tensor:
        """Class logits ``(devices, batch, C)``."""
        amplitudes = self.amplitudes(params, features)
        probabilities = amplitudes.real**2 + amplitudes.imag**2
        differences = probabilities @ self.pair_difference.to(probabilities.device)
        return self.observable_scale * differences[..., : self.num_classes]
