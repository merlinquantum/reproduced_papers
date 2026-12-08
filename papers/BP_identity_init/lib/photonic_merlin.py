"""MerLin adaptation: identity-block initialization of a photonic interferometer.

This module is a photonic *adaptation* of Grant et al. (2019), Fig. 1(a); it is
not part of the reproduction of the paper's qubit experiments.

Mapping:

- The parametrized circuit is a rectangular mesh of Mach-Zehnder
  interferometers on ``m`` modes, the cell of photonic chips and of MerLin's
  ``add_entangling_layer``. A forward cell on modes ``(a, a + 1)`` is, in time
  order: fixed 50:50 coupler, trainable internal phase ``PS(theta)`` on mode
  ``a``, fixed 50:50 coupler, trainable external phase ``PS(phi)`` on mode
  ``a``. Every trainable parameter is a phase shifter. The inverse cell is
  ``PS(-phi)``, inverse coupler, ``PS(-theta)``, inverse coupler, and the
  inverse coupler is the same fixed coupler between two fixed ``PS(pi)`` on
  mode ``a + 1``. The internal phase has a generator with a ``sigma_y`` part
  (``C^dagger n_a C = (1 - sigma_y) / 2``), which the earlier
  ``[BS(theta), PS(phi)]`` cell lacked.
- An identity block is a forward mesh of ``block_depth`` columns followed by
  the mirrored mesh (inverse-type cells in reverse order). Both halves have
  their own parameters; at initialization the mirrored half is set to undo the
  forward half, so the block is the identity (the paper's Eq. 8).
- The input ``|1,0,1,0,...>`` first passes a fixed, untrained column of
  MZIs with internal phase ``preparation_theta`` on the pairs (0,1), (2,3),
  ...; this plays the role
  of the paper's product input ``sqrt(H)^n |0>``: without it the input is a
  photon-number eigenstate and every first-order gradient of a photon-number
  observable vanishes at the identity.
- The observable is ``(n_0 - n_1)(n_2 - n_3)``, i.e. ``Z_0 Z_1`` for dual-rail
  qubits on mode pairs (0,1) and (2,3), computed from the output probabilities.
- All phases are passed to ``merlin.QuantumLayer`` as its input, so the
  ``trials`` circuits of one arm are one batched call and gradients come from
  torch autograd through the MerLin simulation.

Parameters are named ``phi_<index>`` in circuit order; MerLin matches the
columns of the input tensor to the parameters in that order.
"""

from __future__ import annotations

import itertools
import logging
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .data import load_amplitude_dataset
from .experiment_inputs import ANGLE_STREAM, DATA_STREAM, stream_generator

logger = logging.getLogger(__name__)

GRADIENT_MAPS_FILENAME = "merlin_gradient_maps.npz"
INPUT_PREPARED_FOCK = "prepared_fock"
INPUT_MNIST_AMPLITUDE = "mnist_amplitude"
STRUCTURE_MIRRORED = "mirrored"
STRUCTURE_PLAIN = "plain"
KIND_BEAM_SPLITTER = 0
KIND_PHASE_SHIFTER = 1
COMPUTATION_SPACES = {
    "unbunched": {
        "detector_model": "threshold (click / no click)",
        "postselection": (
            "collision-free outcomes only; MerLin renormalizes the probabilities "
            "over them"
        ),
    },
    "fock": {
        "detector_model": "photon-number resolving",
        "postselection": "none",
    },
}


@dataclass
class MeshLayout:
    """Where every parameter of a mesh circuit sits.

    Attributes
    ----------
    num_modes : int
        Number of modes.
    num_blocks : int
        Number of blocks.
    num_cells_per_half : int
        Number of cells in the forward half of one block (and in its second
        half).
    kinds : numpy.ndarray
        Per parameter, ``KIND_BEAM_SPLITTER`` (internal MZI phase, which sets
        the splitting ratio of the tunable beam splitter) or
        ``KIND_PHASE_SHIFTER`` (external phase).
    modes : numpy.ndarray
        Per parameter, the upper mode of its cell.
    columns : numpy.ndarray
        Per parameter, the mesh column in time order (0 is applied first).
    """

    num_modes: int
    num_blocks: int
    num_cells_per_half: int
    kinds: np.ndarray
    modes: np.ndarray
    columns: np.ndarray

    @property
    def num_parameters(self) -> int:
        """Total number of phases."""
        return int(self.kinds.shape[0])

    def last_beam_splitter_on_first_pair(self) -> int:
        """Index of the last-applied internal MZI phase on modes (0, 1)."""
        candidates = np.flatnonzero(
            (self.kinds == KIND_BEAM_SPLITTER) & (self.modes == 0)
        )
        return int(candidates[-1])


def forward_cell_modes(num_modes: int, block_depth: int) -> list[tuple[int, int]]:
    """List the cells of a rectangular mesh as ``(column, upper_mode)``.

    Parameters
    ----------
    num_modes : int
        Number of modes.
    block_depth : int
        Number of columns; even columns couple (0,1), (2,3), ..., odd columns
        (1,2), (3,4), ...

    Returns
    -------
    list[tuple[int, int]]
        Cells in the order they are applied.
    """
    return [
        (column, upper_mode)
        for column in range(block_depth)
        for upper_mode in range(column % 2, num_modes - 1, 2)
    ]


def build_mesh_circuit(
    num_modes: int,
    block_depth: int,
    num_blocks: int,
    structure: str,
    preparation_theta: float | None,
):
    """Build the Perceval circuit of one arm and its parameter layout.

    Parameters
    ----------
    num_modes : int
        Number of modes (even, at least 4).
    block_depth : int
        Number of columns of the forward half of a block; a block has twice as
        many.
    num_blocks : int
        Number of blocks applied one after the other (``M`` in the paper).
    structure : str
        ``"mirrored"``: the second half of each block consists of inverse-type cells
        in reverse order (an identity block when its phases are
        the negated mirror of the first half). ``"plain"``: the second half
        has the same cell positions but forward-type cells (the
        random-initialization baseline of the same depth).
    preparation_theta : float | None
        Internal phase of the fixed MZIs of the preparation column, or None
        for no preparation column (used when the input is a data state).

    Returns
    -------
    tuple[perceval.Circuit, MeshLayout]
        Circuit with parameters ``phi_00000``, ``phi_00001``, ... in circuit
        order, and the layout of those parameters.

    Raises
    ------
    ValueError
        If the structure is unknown or the mode count is unsupported.
    """
    import perceval as pcvl

    if structure not in (STRUCTURE_MIRRORED, STRUCTURE_PLAIN):
        raise ValueError(f"Unknown structure '{structure}'.")
    if num_modes < 4 or num_modes % 2 != 0:
        raise ValueError(
            f"num_modes must be even and at least 4 (observable on modes 0-3), "
            f"got {num_modes}."
        )

    circuit = pcvl.Circuit(num_modes)
    if preparation_theta is not None:
        for upper_mode in range(0, num_modes - 1, 2):
            circuit.add(upper_mode, pcvl.BS())
            circuit.add(upper_mode, pcvl.PS(preparation_theta))
            circuit.add(upper_mode, pcvl.BS())

    kinds: list[int] = []
    modes: list[int] = []
    columns: list[int] = []

    def add_phase(upper_mode: int, column: int, kind: int) -> None:
        circuit.add(upper_mode, pcvl.PS(pcvl.P(f"phi_{len(kinds):05d}")))
        kinds.append(kind)
        modes.append(upper_mode)
        columns.append(column)

    def add_coupler(upper_mode: int, *, inverse: bool) -> None:
        # Fixed 50:50 coupler C. Its inverse is Z C Z with Z = PS(pi) on the
        # lower mode, so the mirrored half uses the same coupler.
        if inverse:
            circuit.add(upper_mode + 1, pcvl.PS(math.pi))
        circuit.add(upper_mode, pcvl.BS())
        if inverse:
            circuit.add(upper_mode + 1, pcvl.PS(math.pi))

    def add_cell(upper_mode: int, column: int, *, inverse_type: bool) -> None:
        if inverse_type:
            # Inverse of the forward cell, in time order.
            add_phase(upper_mode, column, KIND_PHASE_SHIFTER)
            add_coupler(upper_mode, inverse=True)
            add_phase(upper_mode, column, KIND_BEAM_SPLITTER)
            add_coupler(upper_mode, inverse=True)
        else:
            add_coupler(upper_mode, inverse=False)
            add_phase(upper_mode, column, KIND_BEAM_SPLITTER)
            add_coupler(upper_mode, inverse=False)
            add_phase(upper_mode, column, KIND_PHASE_SHIFTER)

    forward_cells = forward_cell_modes(num_modes, block_depth)
    for block in range(num_blocks):
        first_column = 2 * block_depth * block
        for column, upper_mode in forward_cells:
            add_cell(upper_mode, first_column + column, inverse_type=False)
        for column, upper_mode in reversed(forward_cells):
            add_cell(
                upper_mode,
                first_column + 2 * block_depth - 1 - column,
                inverse_type=(structure == STRUCTURE_MIRRORED),
            )
    layout = MeshLayout(
        num_modes=num_modes,
        num_blocks=num_blocks,
        num_cells_per_half=len(forward_cells),
        kinds=np.asarray(kinds),
        modes=np.asarray(modes),
        columns=np.asarray(columns),
    )
    return circuit, layout


def sample_phases(
    init: str,
    structure: str,
    layout: MeshLayout,
    num_trials: int,
    generator: torch.Generator,
    real_dtype: torch.dtype,
) -> torch.Tensor:
    """Draw the initial phases of every trial.

    Parameters
    ----------
    init : str
        ``"random"``: every phase from unif(0, 2 pi). ``"identity_block"``:
        forward-half phases from unif(0, 2 pi) and second-half phases equal to
        the negated mirror, so the block is the identity. ``"zeros"``: all
        phases zero.
    structure : str
        Structure of the circuit the phases are for.
    layout : MeshLayout
        Parameter layout of that circuit.
    num_trials : int
        Number of trials.
    generator : torch.Generator
        CPU generator.
    real_dtype : torch.dtype
        Real dtype of the phases.

    Returns
    -------
    torch.Tensor
        Tensor ``(num_trials, num_parameters)`` in circuit order.

    Raises
    ------
    ValueError
        If the init is unknown or identity-block initialization is requested
        for a plain structure.
    """
    num_parameters = layout.num_parameters
    block_size = num_parameters // layout.num_blocks
    half = block_size // 2
    uniform = (
        2
        * math.pi
        * torch.rand(
            (num_trials, num_parameters), generator=generator, dtype=torch.float64
        )
    )
    if init == "random":
        return uniform.to(real_dtype)
    if init == "zeros":
        return torch.zeros((num_trials, num_parameters), dtype=real_dtype)
    if init == "identity_block":
        if structure != STRUCTURE_MIRRORED:
            raise ValueError(
                "identity_block initialization needs the mirrored structure."
            )
        # Forward half in circuit order is [theta, phi] per cell. The mirrored
        # half lists the cells in reverse order as [phi', theta'], so reversing
        # the whole forward vector of a block gives exactly the matching order.
        pieces = []
        for block in range(layout.num_blocks):
            forward = uniform[:, block * block_size : block * block_size + half]
            pieces += [forward, -torch.flip(forward, dims=[1])]
        return torch.cat(pieces, dim=1).to(real_dtype)
    raise ValueError(f"Unknown init '{init}'.")


def pair_correlation_weights(
    output_keys: list, real_dtype: torch.dtype, device: torch.device
) -> torch.Tensor:
    """Return ``(n_0 - n_1)(n_2 - n_3)`` for every output occupation pattern.

    Parameters
    ----------
    output_keys : list
        ``layer.output_keys``: one occupation tuple per output probability.
    real_dtype : torch.dtype
        Real dtype of the weights.
    device : torch.device
        Device of the weights.

    Returns
    -------
    torch.Tensor
        Tensor ``(num_outputs,)``.
    """
    occupations = torch.tensor(
        [tuple(key) for key in output_keys], dtype=real_dtype, device=device
    )
    return (occupations[:, 0] - occupations[:, 1]) * (
        occupations[:, 2] - occupations[:, 3]
    )


def build_layer(
    num_modes: int,
    block_depth: int,
    num_blocks: int,
    structure: str,
    preparation_theta: float | None,
    computation_space: str,
    real_dtype: torch.dtype,
    device: torch.device,
):
    """Build the MerLin layer of one arm.

    Parameters
    ----------
    num_modes : int
        Number of modes; ``num_modes / 2`` photons enter in ``|1,0,1,0,...>``.
    block_depth : int
        Columns of the forward half of a block.
    num_blocks : int
        Number of blocks.
    structure : str
        ``"mirrored"`` or ``"plain"``.
    preparation_theta : float | None
        Angle of the fixed preparation beam splitters, or None for none.
    computation_space : str
        ``"unbunched"`` (threshold detectors, collision-free outcomes) or
        ``"fock"`` (photon-number-resolving detectors).
    real_dtype : torch.dtype
        Real dtype of the simulation.
    device : torch.device
        Device of the simulation.

    Returns
    -------
    tuple[merlin.QuantumLayer, MeshLayout, list[int]]
        The layer (its input is the batch of phases), the parameter layout and
        the input occupation.

    Raises
    ------
    ValueError
        If the computation space is unknown.
    """
    import merlin as ML
    import perceval as pcvl

    if computation_space not in COMPUTATION_SPACES:
        raise ValueError(
            f"Unknown computation_space '{computation_space}'; expected one of "
            f"{sorted(COMPUTATION_SPACES)}."
        )
    space = {
        "unbunched": ML.ComputationSpace.UNBUNCHED,
        "fock": ML.ComputationSpace.FOCK,
    }[computation_space]
    circuit, layout = build_mesh_circuit(
        num_modes, block_depth, num_blocks, structure, preparation_theta
    )
    input_occupation = [1, 0] * (num_modes // 2)
    layer = ML.QuantumLayer(
        circuit=circuit,
        input_parameters=["phi"],
        input_state=pcvl.BasicState(input_occupation),
        measurement_strategy=ML.MeasurementStrategy.probs(space),
        device=device,
        dtype=real_dtype,
    )
    return layer, layout, input_occupation


def expectation_and_gradient(
    layer, weights: torch.Tensor, phases: torch.Tensor, trial_chunk: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the observable and its gradient with respect to every phase.

    Parameters
    ----------
    layer : merlin.QuantumLayer
        Layer whose input is the batch of phases.
    weights : torch.Tensor
        Observable value of every output pattern.
    phases : torch.Tensor
        Tensor ``(trials, parameters)``.
    trial_chunk : int
        Number of trials simulated per call (memory control).

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor]
        Expectation values ``(trials,)`` and gradients ``(trials, parameters)``,
        both detached.
    """
    expectations = []
    gradients = []
    for start in range(0, phases.shape[0], trial_chunk):
        chunk = phases[start : start + trial_chunk].clone().requires_grad_(True)
        probabilities = layer(chunk).to(weights.dtype)
        expectation = probabilities @ weights
        # Trials are independent, so the gradient of the sum is the per-trial
        # gradient.
        (gradient,) = torch.autograd.grad(expectation.sum(), chunk)
        expectations.append(expectation.detach())
        gradients.append(gradient.detach())
    return torch.cat(expectations), torch.cat(gradients)


def collision_free_occupations(
    num_modes: int, num_photons: int
) -> list[tuple[int, ...]]:
    """List the occupations with at most one photon per mode.

    Parameters
    ----------
    num_modes : int
        Number of modes.
    num_photons : int
        Number of photons.

    Returns
    -------
    list[tuple[int, ...]]
        ``C(num_modes, num_photons)`` occupation tuples, in lexicographic order
        of the occupied modes. Amplitude ``k`` of a data state is carried by
        occupation ``k`` of this list.
    """
    return [
        tuple(1 if mode in occupied else 0 for mode in range(num_modes))
        for occupied in itertools.combinations(range(num_modes), num_photons)
    ]


def image_qubits_for_modes(num_modes: int) -> int:
    """Largest ``k`` such that ``2**k`` pixels fit in the collision-free space.

    Parameters
    ----------
    num_modes : int
        Number of modes; ``num_modes / 2`` photons.

    Returns
    -------
    int
        ``floor(log2(C(m, m/2)))``: 2, 4, 6, 7 for 4, 6, 8, 10 modes.
    """
    return int(math.floor(math.log2(math.comb(num_modes, num_modes // 2))))


def embed_in_collision_free_space(
    amplitudes: torch.Tensor, dimension: int
) -> torch.Tensor:
    """Zero-pad unit vectors to the dimension of the collision-free space.

    Parameters
    ----------
    amplitudes : torch.Tensor
        Real tensor ``(count, pixels)`` with unit-norm rows.
    dimension : int
        ``C(m, m/2)``; must be at least ``pixels``.

    Returns
    -------
    torch.Tensor
        Real tensor ``(count, dimension)``; the extra entries are zero.

    Raises
    ------
    ValueError
        If the vectors are longer than the space.
    """
    count, pixels = amplitudes.shape
    if pixels > dimension:
        raise ValueError(
            f"{pixels} amplitudes do not fit in a {dimension}-dimensional space."
        )
    padded = torch.zeros((count, dimension), dtype=amplitudes.dtype)
    padded[:, :pixels] = amplitudes
    return padded


class AmplitudeInputModel:
    """Mesh circuit applied to a superposition of collision-free input states.

    ``merlin.QuantumLayer.forward`` takes either circuit phases or an input
    state, not both, and here both change from trial to trial. The model
    therefore uses the layer's own building blocks one level down: the
    converter turns the batch of phases into the batch of ``m x m`` unitaries,
    and the SLOS simulation graph gives the output amplitudes for one input
    occupation. Stacking these over the collision-free inputs gives the
    Fock-space isometry of every trial, which is then applied to the input
    amplitudes. Everything is differentiable with torch autograd.

    Attributes
    ----------
    layout : MeshLayout
        Parameter layout of the circuit.
    input_occupations : list[tuple[int, ...]]
        Collision-free input occupations (columns of the isometry).
    output_keys : list[tuple[int, ...]]
        Output occupations (rows of the isometry), full Fock space.
    computation_space : str
        ``"fock"`` or ``"unbunched"`` detection model used by
        :meth:`probabilities`.
    """

    def __init__(
        self,
        num_modes: int,
        block_depth: int,
        num_blocks: int,
        structure: str,
        computation_space: str,
        real_dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        import merlin as ML
        import perceval as pcvl

        if computation_space not in COMPUTATION_SPACES:
            raise ValueError(
                f"Unknown computation_space '{computation_space}'; expected one of "
                f"{sorted(COMPUTATION_SPACES)}."
            )
        circuit, self.layout = build_mesh_circuit(
            num_modes, block_depth, num_blocks, structure, None
        )
        self.input_occupations = collision_free_occupations(num_modes, num_modes // 2)
        # The layer is kept alive because the converter and the graph belong
        # to it; its own input state is only a placeholder.
        self._layer = ML.QuantumLayer(
            circuit=circuit,
            input_parameters=["phi"],
            input_state=pcvl.BasicState(list(self.input_occupations[0])),
            measurement_strategy=ML.MeasurementStrategy.amplitudes(
                ML.ComputationSpace.FOCK
            ),
            device=device,
            dtype=real_dtype,
        )
        self._converter = self._layer.computation_process.converter
        self._graph = self._layer.computation_process.simulation_graph
        self.output_keys = [tuple(key) for key in self._layer.output_keys]
        self.computation_space = computation_space
        self.weights = pair_correlation_weights(self.output_keys, real_dtype, device)
        self._collision_free_outputs = torch.tensor(
            [max(key) <= 1 for key in self.output_keys], device=device
        )

    def isometry(self, phases: torch.Tensor) -> torch.Tensor:
        """Return the Fock-space isometry of every trial.

        Parameters
        ----------
        phases : torch.Tensor
            Tensor ``(trials, parameters)``.

        Returns
        -------
        torch.Tensor
            Complex tensor ``(trials, outputs, inputs)``: column ``k`` holds the
            output amplitudes for input occupation ``k``.

        Raises
        ------
        RuntimeError
            If the simulation graph orders its outputs differently from the
            layer.
        """
        unitary = self._converter.to_tensor(phases)
        columns = []
        for occupation in self.input_occupations:
            keys, amplitudes = self._graph.compute(unitary, list(occupation))
            if keys is not None and [tuple(key) for key in keys] != self.output_keys:
                raise RuntimeError(
                    "The simulation graph and the layer disagree on the output order."
                )
            columns.append(amplitudes)
        return torch.stack(columns, dim=2)

    def probabilities(self, output_amplitudes: torch.Tensor) -> torch.Tensor:
        """Turn output amplitudes into detection probabilities.

        Parameters
        ----------
        output_amplitudes : torch.Tensor
            Complex tensor ``(trials, outputs, inputs)``.

        Returns
        -------
        torch.Tensor
            Real tensor of the same shape. FOCK: ``|amplitude|^2``. UNBUNCHED:
            the same restricted to collision-free outcomes and renormalized
            (threshold detectors with postselection on no bunching).

        Raises
        ------
        FloatingPointError
            If the postselected probability of some input is zero.
        """
        probabilities = (
            output_amplitudes.real.square() + output_amplitudes.imag.square()
        )
        if self.computation_space == "fock":
            return probabilities
        kept = probabilities * self._collision_free_outputs[None, :, None]
        success = kept.sum(dim=1, keepdim=True)
        if bool((success <= 0).any()):
            raise FloatingPointError(
                "Zero probability of a collision-free outcome; cannot renormalize."
            )
        return kept / success

    def expectation(
        self, isometry: torch.Tensor, input_amplitudes: torch.Tensor
    ) -> torch.Tensor:
        """Return the observable for every trial and input state.

        Parameters
        ----------
        isometry : torch.Tensor
            Output of :meth:`isometry`.
        input_amplitudes : torch.Tensor
            Complex tensor ``(trials, inputs, states)``.

        Returns
        -------
        torch.Tensor
            Real tensor ``(trials, states)``.
        """
        probabilities = self.probabilities(isometry @ input_amplitudes)
        return (probabilities * self.weights[None, :, None]).sum(dim=1)

    def expectation_and_gradient(
        self, phases: torch.Tensor, input_states: torch.Tensor, trial_chunk: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the observable and its gradient for one input state per trial.

        Parameters
        ----------
        phases : torch.Tensor
            Tensor ``(trials, parameters)``.
        input_states : torch.Tensor
            Complex tensor ``(trials, inputs)``.
        trial_chunk : int
            Number of trials simulated per call (memory control).

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor]
            Expectation values ``(trials,)`` and gradients
            ``(trials, parameters)``, both detached.
        """
        expectations = []
        gradients = []
        for start in range(0, phases.shape[0], trial_chunk):
            chunk = phases[start : start + trial_chunk].clone().requires_grad_(True)
            states = input_states[start : start + trial_chunk, :, None]
            expectation = self.expectation(self.isometry(chunk), states)[:, 0]
            (gradient,) = torch.autograd.grad(expectation.sum(), chunk)
            expectations.append(expectation.detach())
            gradients.append(gradient.detach())
        return torch.cat(expectations), torch.cat(gradients)


def _ln_slope(sizes: list[int], values: list[float]) -> float | None:
    if len(sizes) < 2 or any(value <= 0 for value in values):
        return None
    slope, _ = np.polyfit(np.asarray(sizes), np.log(np.asarray(values)), 1)
    return float(slope)


def run_merlin_gradient_variance(
    cfg: dict[str, Any],
    run_dir: Path,
    real_dtype: torch.dtype,
    device: torch.device,
) -> dict[str, Any]:
    """Run the photonic gradient-at-initialization experiment.

    Parameters
    ----------
    cfg : dict
        Resolved configuration. Uses ``seed``, ``trials``, ``repetitions``,
        ``arms`` and ``photonic`` (``input``: ``"prepared_fock"`` or
        ``"mnist_amplitude"``; ``num_modes`` as a list, ``num_blocks``,
        ``block_depth``, ``computation_space``, ``preparation_theta``,
        ``trial_chunk``); with MNIST inputs also ``data`` and ``data_root``.
    run_dir : pathlib.Path
        Run directory. ``merlin_gradient_maps.npz`` is written there with, per
        ``<arm>/m<modes>/rep<r>``, the arrays ``mean_square``, ``variance`` and
        ``mean`` of the gradient across trials (one entry per phase), and per
        ``layout/<structure>/m<modes>`` the arrays ``kinds``, ``modes`` and
        ``columns`` that locate every phase.
    real_dtype : torch.dtype
        Real dtype of the simulation.
    device : torch.device
        Device of the simulation.

    Returns
    -------
    dict
        Metrics: per arm, the mean squared gradient (and variance) of the
        reported beam splitter per mode count with its ln-slope, summaries of
        the whole map, and the hardware-aware description of every executed
        configuration.
    """
    seed = int(cfg["seed"])
    num_trials = int(cfg["trials"])
    num_repetitions = int(cfg["repetitions"])
    photonic_cfg = cfg["photonic"]
    mode_counts = [int(value) for value in photonic_cfg["num_modes"]]
    block_depth = int(photonic_cfg["block_depth"])
    num_blocks = int(photonic_cfg["num_blocks"])
    computation_space = photonic_cfg["computation_space"]
    input_kind = photonic_cfg["input"]
    if input_kind not in (INPUT_PREPARED_FOCK, INPUT_MNIST_AMPLITUDE):
        raise ValueError(f"Unknown photonic input '{input_kind}'.")
    uses_mnist = input_kind == INPUT_MNIST_AMPLITUDE
    # A data state replaces the preparation column, as in the paper's Fig. 1(b).
    preparation_theta = None if uses_mnist else float(photonic_cfg["preparation_theta"])
    trial_chunk = int(photonic_cfg["trial_chunk"])
    arms = cfg["arms"]

    logger.info(
        "DATASET_READY | dataset=%s | split=%s | images=%s",
        cfg["data"]["dataset"] if uses_mnist else "none",
        "train" if uses_mnist else "none",
        cfg["data"]["num_images"] if uses_mnist else 0,
    )
    arrays: dict[str, np.ndarray] = {}
    hardware: dict[str, Any] = {}
    reported_index: dict[tuple[str, int], int] = {}

    for num_modes in mode_counts:
        size_started = time.perf_counter()
        input_dimension = math.comb(num_modes, num_modes // 2)
        image_states = None
        if uses_mnist:
            image_qubits = image_qubits_for_modes(num_modes)
            image_states = embed_in_collision_free_space(
                load_amplitude_dataset(
                    cfg["data"], cfg["data_root"], "train", image_qubits, real_dtype
                )["amplitudes"],
                input_dimension,
            )
        for arm in arms:
            if uses_mnist:
                model = AmplitudeInputModel(
                    num_modes,
                    block_depth,
                    num_blocks,
                    arm["structure"],
                    computation_space,
                    real_dtype,
                    device,
                )
                layout = model.layout
                num_outputs = len(model.output_keys)
            else:
                layer, layout, input_occupation = build_layer(
                    num_modes,
                    block_depth,
                    num_blocks,
                    arm["structure"],
                    preparation_theta,
                    computation_space,
                    real_dtype,
                    device,
                )
                weights = pair_correlation_weights(
                    layer.output_keys, real_dtype, device
                )
                num_outputs = len(layer.output_keys)
            reported_index[(arm["name"], num_modes)] = (
                layout.last_beam_splitter_on_first_pair()
            )
            layout_key = f"layout/{arm['structure']}/m{num_modes}"
            arrays[f"{layout_key}/kinds"] = layout.kinds
            arrays[f"{layout_key}/modes"] = layout.modes
            arrays[f"{layout_key}/columns"] = layout.columns
            for repetition in range(num_repetitions):
                logger.info(
                    "EVALUATION_STARTED | arm=%s | modes=%d | photons=%d | "
                    "repetition=%d | trials=%d | outputs=%d | parameters=%d",
                    arm["name"],
                    num_modes,
                    num_modes // 2,
                    repetition,
                    num_trials,
                    num_outputs,
                    layout.num_parameters,
                )
                phases = sample_phases(
                    arm["init"],
                    arm["structure"],
                    layout,
                    num_trials,
                    stream_generator(seed, repetition, ANGLE_STREAM),
                    real_dtype,
                ).to(device)
                if uses_mnist:
                    # One random image per trial, the same for every arm.
                    image_indices = torch.randint(
                        0,
                        image_states.shape[0],
                        (num_trials,),
                        generator=stream_generator(seed, repetition, DATA_STREAM),
                    )
                    input_states = (
                        image_states[image_indices].to(device).to(torch.complex128)
                        if real_dtype == torch.float64
                        else image_states[image_indices].to(device).to(torch.complex64)
                    )
                    _, gradients = model.expectation_and_gradient(
                        phases, input_states, trial_chunk
                    )
                else:
                    _, gradients = expectation_and_gradient(
                        layer, weights, phases, trial_chunk
                    )
                key = f"{arm['name']}/m{num_modes}/rep{repetition}"
                arrays[f"{key}/mean_square"] = (
                    gradients.square().mean(dim=0).cpu().numpy()
                )
                arrays[f"{key}/variance"] = gradients.var(dim=0).cpu().numpy()
                arrays[f"{key}/mean"] = gradients.mean(dim=0).cpu().numpy()
                index = reported_index[(arm["name"], num_modes)]
                logger.info(
                    "EVALUATION_COMPLETED | arm=%s | modes=%d | repetition=%d | "
                    "reported_mean_square=%.6e | map_median=%.6e | map_max=%.6e",
                    arm["name"],
                    num_modes,
                    repetition,
                    float(arrays[f"{key}/mean_square"][index]),
                    float(np.median(arrays[f"{key}/mean_square"])),
                    float(arrays[f"{key}/mean_square"].max()),
                )
        if uses_mnist:
            pixels = 2**image_qubits
            input_description = (
                f"superposition of the {input_dimension} collision-free states of "
                f"{num_modes // 2} photons in {num_modes} modes (assumed prepared)"
            )
            encoding_description = (
                f"amplitude encoding of one MNIST image per trial: {pixels} pixels "
                f"(bilinear resize), zero-padded to {input_dimension} amplitudes, "
                "unit norm; no preparation column"
            )
            strategy_description = (
                "MeasurementStrategy.amplitudes(ComputationSpace.FOCK) per input "
                "occupation through the layer's converter and simulation graph; "
                f"probabilities for {computation_space.upper()} detection; "
                "observable (n0-n1)(n2-n3)"
            )
        else:
            input_description = input_occupation
            encoding_description = (
                "none (no data); fixed preparation column of "
                f"MZIs (internal phase {preparation_theta:.6f}) on mode pairs (0,1), (2,3), ..."
            )
            strategy_description = (
                f"MeasurementStrategy.probs(ComputationSpace."
                f"{computation_space.upper()}); observable (n0-n1)(n2-n3) from "
                "the probabilities"
            )
        hardware[str(num_modes)] = {
            "computation_space": computation_space.upper(),
            "detector_model": COMPUTATION_SPACES[computation_space]["detector_model"],
            "photon_number": num_modes // 2,
            "number_of_modes": num_modes,
            "input_state": input_description,
            "encoding": encoding_description,
            "measurement_strategy": strategy_description,
            "postselection": COMPUTATION_SPACES[computation_space]["postselection"],
            "simulator_or_qpu": "MerLin simulator (analytic probabilities, no QPU)",
            "shot_count": "n/a (analytic)",
            "gradients": "exact, torch autograd through the simulation",
            "number_of_outputs": num_outputs,
            "block_depth_columns": block_depth,
            "number_of_blocks": num_blocks,
            "wall_clock_seconds": time.perf_counter() - size_started,
            "seeds": [
                seed + 1000 * repetition for repetition in range(num_repetitions)
            ],
        }

    maps_path = run_dir / GRADIENT_MAPS_FILENAME
    np.savez_compressed(maps_path, **arrays)
    logger.info("ARTIFACT_WRITTEN | path=%s | arrays=%d", maps_path.name, len(arrays))

    metrics: dict[str, Any] = {
        "experiment": "merlin_gradient_variance",
        "adaptation": "MerLin photonic adaptation (not the paper's qubit experiment)",
        "trials": num_trials,
        "repetitions": num_repetitions,
        "mode_counts": mode_counts,
        "computation_space": computation_space,
        "block_depth": block_depth,
        "num_blocks": num_blocks,
        "input": input_kind,
        "gradient_maps_path": GRADIENT_MAPS_FILENAME,
        "hardware": hardware,
        "arms": {},
    }
    for arm in arms:
        arm_name = arm["name"]
        reported: dict[str, Any] = {}
        map_summary: dict[str, Any] = {}
        mean_values = []
        for num_modes in mode_counts:
            index = reported_index[(arm_name, num_modes)]
            per_repetition = {
                statistic: [
                    float(
                        arrays[f"{arm_name}/m{num_modes}/rep{repetition}/{statistic}"][
                            index
                        ]
                    )
                    for repetition in range(num_repetitions)
                ]
                for statistic in ("mean_square", "variance")
            }
            mean_values.append(float(np.mean(per_repetition["mean_square"])))
            reported[str(num_modes)] = {
                "parameter_index": index,
                "mean_square_per_repetition": per_repetition["mean_square"],
                "mean_square": float(np.mean(per_repetition["mean_square"])),
                "mean_square_std_across_repetitions": float(
                    np.std(per_repetition["mean_square"])
                ),
                "variance": float(np.mean(per_repetition["variance"])),
            }
            mean_map = np.mean(
                [
                    arrays[f"{arm_name}/m{num_modes}/rep{repetition}/mean_square"]
                    for repetition in range(num_repetitions)
                ],
                axis=0,
            )
            columns = arrays[f"layout/{arm['structure']}/m{num_modes}/columns"]
            map_summary[str(num_modes)] = {
                "min": float(mean_map.min()),
                "median": float(np.median(mean_map)),
                "max": float(mean_map.max()),
                "fraction_nonzero": float((mean_map > 1e-20).mean()),
                "mean_by_column": [
                    float(mean_map[columns == column].mean())
                    for column in range(2 * block_depth * num_blocks)
                ],
            }
        metrics["arms"][arm_name] = {
            "reported_parameter": (
                "last-applied internal MZI phase (tunable beam splitter) on modes (0, 1)"
            ),
            "reported_by_mode_count": reported,
            "ln_slope_per_mode": _ln_slope(mode_counts, mean_values),
            "map_summary": map_summary,
        }
    return metrics
