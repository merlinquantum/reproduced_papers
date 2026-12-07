"""Photonic (MerLin) adaptation of the slimmable QNN. Not the paper's model.

The gate-model eSQNN of the paper is mapped onto a linear-optical interferometer
(Phase 4 plan in LOG.md): ``n`` = 3 photons in ``m`` = 6 modes, input
``|1,0,1,0,1,0>``, a fixed encoder of beam-splitter columns and data phase
shifters, then ``L`` trainable blocks. Sub-model ``l`` is the encoder followed
by blocks ``1..l`` and is read out after block ``l``, as in the gate model.

Two block types, 12 phases each (36 parameters for ``L = 3``, as Table I):

* ``"mzi_mesh"`` (eSQNN counterpart): MZIs on mode pairs (0,1), (2,3), (4,5),
  then (1,2), (3,4), plus phases on modes 0 and 5. Each MZI is
  ``BS, PS(pi + phi_int), BS, PS(pi + phi_ext)``, which is exactly the identity
  at ``phi = 0`` in Perceval's beam-splitter convention, so a block can leave
  the state unchanged (the role of the paper's controlled gates).
* ``"phase_fixed_mixing"`` (Vanilla SQNN / Vanilla QFL counterpart): trainable
  phases on all 6 modes, a fixed 50:50 beam-splitter column, phases on all 6
  modes, a second fixed column. Like the fixed CNOT ring, the fixed mixing
  cannot be switched off.

The state is kept in the full Fock space (photon-number-resolving detection):
collision-free post-selection would discard about 60% of events (LOG.md,
Phase 4 amendment). The class readout is ``V_c = 1 - 2<n_c>`` for modes
``c = 0..3``, the photonic counterpart of ``Z_c = 1 - 2 n_c``.

Trainable phases are declared to MerLin as *input* parameters so that every
depth shares one explicit parameter tensor of shape ``(L, 12)``; this keeps the
interface of ``lib.model.SlimmableQNN`` used by the federated loop.
"""

from __future__ import annotations

import math

import merlin as ml
import perceval as pcvl
import torch

from .simulator import complex_dtype_for

PHOTONIC_ARCHITECTURES = ("mzi_mesh", "phase_fixed_mixing")
INITIALISATIONS = ("uniform", "normal")
NUM_MODES = 6
NUM_PHOTONS = 3
INPUT_STATE = (1, 0, 1, 0, 1, 0)
NUM_CLASSES = 4
PARAMETERS_PER_BLOCK = 12
NUM_PIXELS = 16
# Left/right halves of the modes for the bipartite entanglement entropy.
LEFT_MODES = (0, 1, 2)


def _beam_splitter_column(circuit: pcvl.Circuit, first_mode: int) -> None:
    for mode in range(first_mode, NUM_MODES - 1, 2):
        circuit.add(mode, pcvl.BS())


def _add_encoder(circuit: pcvl.Circuit) -> None:
    """Fixed beam-splitter columns interleaved with 16 data phase shifters.

    The phase values (scaled pixels) are supplied at call time.

    Pixels (row-major) 0-5 go on modes 0-5, 6-11 on modes 0-5 and 12-15 on
    modes 0-3. Phases need a preceding beam splitter to act on a Fock input.
    """
    pixel = 0
    for stage, first_mode in enumerate((0, 1, 0)):
        _beam_splitter_column(circuit, first_mode)
        modes = range(NUM_MODES) if stage < 2 else range(NUM_PIXELS - 2 * NUM_MODES)
        for mode in modes:
            circuit.add(mode, pcvl.PS(pcvl.P(f"px{pixel:02d}")))
            pixel += 1
    _beam_splitter_column(circuit, 1)


def _add_mzi_block(circuit: pcvl.Circuit, prefix: str) -> None:
    index = 0

    def phase(mode: int) -> None:
        nonlocal index
        circuit.add(mode, pcvl.PS(pcvl.P(f"{prefix}_{index:02d}")))
        index += 1

    for first_mode in (0, 1):
        for mode in range(first_mode, NUM_MODES - 1, 2):
            circuit.add(mode, pcvl.BS())
            circuit.add(mode, pcvl.PS(math.pi))
            phase(mode)
            circuit.add(mode, pcvl.BS())
            circuit.add(mode, pcvl.PS(math.pi))
            phase(mode)
    phase(0)
    phase(NUM_MODES - 1)
    assert index == PARAMETERS_PER_BLOCK


def _add_fixed_mixing_block(circuit: pcvl.Circuit, prefix: str) -> None:
    index = 0
    for first_mode in (0, 1):
        for mode in range(NUM_MODES):
            circuit.add(mode, pcvl.PS(pcvl.P(f"{prefix}_{index:02d}")))
            index += 1
        _beam_splitter_column(circuit, first_mode)
    assert index == PARAMETERS_PER_BLOCK


def build_depth_circuit(architecture: str, depth: int) -> pcvl.Circuit:
    """Return the Perceval circuit of sub-model ``depth`` (encoder + ``depth`` blocks)."""
    circuit = pcvl.Circuit(NUM_MODES)
    _add_encoder(circuit)
    add_block = (
        _add_mzi_block if architecture == "mzi_mesh" else _add_fixed_mixing_block
    )
    for layer in range(depth):
        add_block(circuit, f"th{layer}")
    return circuit


class PhotonicSlimmableQNN:
    """Stateless photonic slimmable QNN with the interface of ``SlimmableQNN``.

    Parameters
    ----------
    architecture : str
        ``"mzi_mesh"`` or ``"phase_fixed_mixing"``.
    num_layers : int
        Number of trainable blocks ``L``.
    observable_scale : float
        Logit scale ``a`` of Eq. 8.
    dtype : torch.dtype
        Real simulation dtype, ``torch.float32`` or ``torch.float64``.
    init : str
        ``"uniform"`` (``U[0, init_scale)``) or ``"normal"``
        (``N(0, init_scale**2)``; small scales start every MZI block near the
        identity). Default value is "uniform".
    init_scale : float
        Scale of the initial phases. Default value is ``2*pi``.
    encoding_scale : float
        Pixel ``x`` in ``[0, 1]`` becomes the phase ``encoding_scale * x``.
        Default value is ``pi`` (the gate model's rotation scale).

    Raises
    ------
    ValueError
        If an option is unknown or ``num_layers`` is below 1.
    """

    has_quantum_state = True

    def __init__(
        self,
        architecture: str,
        num_layers: int,
        observable_scale: float,
        dtype: torch.dtype = torch.float32,
        init: str = "uniform",
        init_scale: float = 2 * math.pi,
        encoding_scale: float = math.pi,
    ):
        if architecture not in PHOTONIC_ARCHITECTURES:
            raise ValueError(
                f"Unknown photonic architecture '{architecture}'; use {PHOTONIC_ARCHITECTURES}"
            )
        if num_layers < 1:
            raise ValueError("num_layers must be at least 1")
        if init not in INITIALISATIONS:
            raise ValueError(f"Unknown init '{init}'; use {INITIALISATIONS}")
        self.architecture = architecture
        self.num_layers = num_layers
        self.observable_scale = observable_scale
        self.dtype = dtype
        self.complex_dtype = complex_dtype_for(dtype)
        self.init = init
        self.init_scale = init_scale
        self.encoding_scale = encoding_scale
        self.computation_space = ml.ComputationSpace.FOCK
        self.layers = [
            ml.QuantumLayer(
                circuit=build_depth_circuit(architecture, depth),
                n_photons=NUM_PHOTONS,
                input_state=list(INPUT_STATE),
                trainable_parameters=[],
                input_parameters=["px"] + [f"th{layer}" for layer in range(depth)],
                measurement_strategy=ml.MeasurementStrategy.amplitudes(
                    computation_space=self.computation_space
                ),
                dtype=dtype,
            )
            for depth in range(1, num_layers + 1)
        ]
        keys = torch.tensor(self.layers[0].output_keys, dtype=dtype)
        if keys.shape[1] != NUM_MODES or not torch.all(keys.sum(dim=1) == NUM_PHOTONS):
            raise RuntimeError(f"Unexpected MerLin output keys of shape {keys.shape}")
        # Photon number in each class mode for every Fock basis state, (D, 4).
        self._class_mode_occupation = keys[:, :NUM_CLASSES]
        self._left_index, self._right_index, self._bipartite_shape = (
            self._bipartition_indices(self.layers[0].output_keys)
        )

    @staticmethod
    def _bipartition_indices(output_keys):
        left_patterns, right_patterns = {}, {}
        left_index, right_index = [], []
        for key in output_keys:
            left = tuple(key[mode] for mode in LEFT_MODES)
            right = tuple(
                key[mode] for mode in range(NUM_MODES) if mode not in LEFT_MODES
            )
            left_index.append(left_patterns.setdefault(left, len(left_patterns)))
            right_index.append(right_patterns.setdefault(right, len(right_patterns)))
        return (
            torch.tensor(left_index),
            torch.tensor(right_index),
            (len(left_patterns), len(right_patterns)),
        )

    @property
    def parameter_shape(self) -> tuple[int, int]:
        """Shape ``(L, 12)`` of the phase tensor; row ``l`` is block ``l+1``."""
        return (self.num_layers, PARAMETERS_PER_BLOCK)

    def initial_parameters(self, generator: torch.Generator) -> torch.Tensor:
        """Draw initial phases (same distributions as ``SlimmableQNN``)."""
        if self.init == "uniform":
            values = torch.rand(
                self.parameter_shape, generator=generator, dtype=self.dtype
            )
        else:
            values = torch.randn(
                self.parameter_shape, generator=generator, dtype=self.dtype
            )
        return values * self.init_scale

    def states_per_depth(
        self, parameters: torch.Tensor, images: torch.Tensor
    ) -> list[torch.Tensor]:
        """Return Fock-space amplitudes ``(B, 56)`` after blocks ``1..L``."""
        batch = images.shape[0]
        pixel_phases = self.encoding_scale * images.to(self.dtype).reshape(
            batch, NUM_PIXELS
        )
        block_phases = [
            parameters[layer].expand(batch, -1) for layer in range(self.num_layers)
        ]
        return [
            layer(pixel_phases, *block_phases[: depth + 1])
            for depth, layer in enumerate(self.layers)
        ]

    def logits_from_states(self, states: list[torch.Tensor]) -> list[torch.Tensor]:
        """Return ``a * (1 - 2<n_c>)`` for class modes ``c = 0..3``."""
        occupation = self._class_mode_occupation
        logits = []
        for state in states:
            probabilities = state.real**2 + state.imag**2
            mean_photons = probabilities @ occupation.to(probabilities.device)
            logits.append(self.observable_scale * (1.0 - 2.0 * mean_photons))
        return logits

    def entanglement_entropy(
        self, state: torch.Tensor, eps: float = 1e-12
    ) -> torch.Tensor:
        """Von Neumann entropy (natural log) across modes {0,1,2} | {3,4,5}."""
        batch = state.shape[0]
        rows, cols = self._bipartite_shape
        matrix = state.new_zeros(batch, rows * cols)
        flat_index = (self._left_index * cols + self._right_index).to(state.device)
        matrix[:, flat_index] = state
        squared = torch.linalg.svdvals(matrix.reshape(batch, rows, cols)) ** 2
        squared = squared.clamp_min(eps)
        return -(squared * torch.log(squared)).sum(dim=1)
