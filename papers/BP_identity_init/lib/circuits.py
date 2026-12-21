"""Layered ansatz, identity-block initialization and exact gradients.

The ansatz is the one of McClean et al. (2018), Fig. 2, used by Grant et al.
(2019), Sec. 4.1: every layer applies one rotation ``exp(-i theta V)`` per qubit,
``V`` drawn from {X, Y, Z}, followed by a nearest-neighbour controlled-Z ladder.

An identity block (Grant et al., Eqs. 7-8) is ``2 L`` layers in which one half is
the adjoint of the other half. The adjoint of a layer ``CZ . R`` is ``R^dagger .
CZ``, so adjoint layers apply the CZ ladder *before* their rotations
(``cz_first``) and use the mirrored axes with negated angles.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from .statevector import (
    MAX_FUSED_QUBITS,
    apply_leading_gates,
    apply_observable,
    complex_dtype_for,
    cz_ladder_signs,
    fuse_gates,
    leading_reduced_matrix,
    pauli_matrices,
    pauli_matrix_elements_from_reduced,
    qubit_groups,
    rotation_gates,
)

STRUCTURE_PLAIN = "plain"
STRUCTURE_MIRRORED = "mirrored"
INIT_IDENTITY_BLOCK = "identity_block"
INIT_RANDOM = "random"
INIT_ZEROS = "zeros"
ORDER_FORWARD_THEN_ADJOINT = "forward_then_adjoint"
ORDER_ADJOINT_THEN_FORWARD = "adjoint_then_forward"


@dataclass
class LayeredCircuit:
    """A batch of layered circuits, one per trial.

    Attributes
    ----------
    axes : torch.Tensor
        Integer tensor ``(trials, layers, qubits)``; rotation axis of each gate.
    angles : torch.Tensor
        Real tensor ``(trials, layers, qubits)``; the trainable parameters.
    cz_first : torch.Tensor
        Boolean tensor ``(layers,)``. False: rotations then CZ ladder (a forward
        layer). True: CZ ladder then rotations (the adjoint of a forward layer).
    angle_scale : float
        Gates are ``exp(-i * angle_scale * angle * V)``.
    """

    axes: torch.Tensor
    angles: torch.Tensor
    cz_first: torch.Tensor
    angle_scale: float

    @property
    def num_trials(self) -> int:
        """Number of independent circuits in the batch."""
        return self.angles.shape[0]

    @property
    def num_layers(self) -> int:
        """Number of layers of every circuit."""
        return self.angles.shape[1]

    @property
    def num_qubits(self) -> int:
        """Number of qubits of every circuit."""
        return self.angles.shape[2]


def sample_rotation_axes(
    num_trials: int, num_layers: int, num_qubits: int, generator: torch.Generator
) -> torch.Tensor:
    """Draw every rotation axis uniformly from {X, Y, Z}.

    Parameters
    ----------
    num_trials : int
        Number of independent circuits.
    num_layers : int
        Number of layers.
    num_qubits : int
        Number of qubits.
    generator : torch.Generator
        CPU generator; the same seed gives the same axes on every device.

    Returns
    -------
    torch.Tensor
        Integer tensor ``(num_trials, num_layers, num_qubits)`` on the CPU.
    """
    return torch.randint(
        0, 3, (num_trials, num_layers, num_qubits), generator=generator
    )


def sample_uniform_angles(
    num_trials: int,
    num_layers: int,
    num_qubits: int,
    generator: torch.Generator,
    real_dtype: torch.dtype,
) -> torch.Tensor:
    """Draw every angle from unif(0, 2 pi), as in Grant et al. Sec. 4.1.

    Parameters
    ----------
    num_trials : int
        Number of independent circuits.
    num_layers : int
        Number of layers.
    num_qubits : int
        Number of qubits.
    generator : torch.Generator
        CPU generator.
    real_dtype : torch.dtype
        Real dtype of the simulation.

    Returns
    -------
    torch.Tensor
        Real tensor ``(num_trials, num_layers, num_qubits)`` on the CPU.
    """
    uniform = torch.rand(
        (num_trials, num_layers, num_qubits),
        generator=generator,
        dtype=torch.float64,
    )
    return (2 * math.pi * uniform).to(real_dtype)


def build_circuit(
    *,
    structure: str,
    init: str,
    num_blocks: int,
    block_depth: int,
    sampled_axes: torch.Tensor,
    sampled_angles: torch.Tensor,
    angle_scale: float,
    block_order: str,
) -> LayeredCircuit:
    """Assemble a batch of circuits with ``2 * block_depth * num_blocks`` layers.

    Parameters
    ----------
    structure : str
        ``"plain"``: every layer is rotations then CZ (the random circuit of
        McClean et al.). ``"mirrored"``: ``num_blocks`` blocks whose adjoint half
        mirrors the axes of the forward half (Grant et al. Eq. 7).
    init : str
        ``"random"``: every angle is the sampled one. ``"zeros"``: every angle is
        zero. ``"identity_block"``: forward-half angles are the sampled ones and
        adjoint-half angles are their negated mirror, so each block is the
        identity (Eq. 8). Requires the mirrored structure.
    num_blocks : int
        Number of blocks ``M``.
    block_depth : int
        Half-depth ``L`` of a block.
    sampled_axes : torch.Tensor
        Integer tensor ``(trials, 2 * L * M, qubits)``.
    sampled_angles : torch.Tensor
        Real tensor ``(trials, 2 * L * M, qubits)``.
    angle_scale : float
        Multiplier of the angle inside the exponential (1 = paper convention).
    block_order : str
        Time order of the two halves of a mirrored block.
        ``"forward_then_adjoint"`` applies the forward layers first;
        ``"adjoint_then_forward"`` is the literal operator order of Eq. 7, where
        the adjoint half acts on the input first. Ignored for the plain
        structure.

    Returns
    -------
    LayeredCircuit
        Circuit batch. ``angles`` is a fresh tensor that the caller may train.

    Raises
    ------
    ValueError
        If an option is unknown, the sampled tensors have the wrong depth, or
        identity-block initialization is requested for a plain structure.
    """
    num_layers = 2 * block_depth * num_blocks
    if sampled_axes.shape != sampled_angles.shape:
        raise ValueError(
            f"Axes {tuple(sampled_axes.shape)} and angles "
            f"{tuple(sampled_angles.shape)} must have the same shape."
        )
    if sampled_axes.shape[1] != num_layers:
        raise ValueError(
            f"Expected {num_layers} sampled layers, got {sampled_axes.shape[1]}."
        )
    if init not in (INIT_IDENTITY_BLOCK, INIT_RANDOM, INIT_ZEROS):
        raise ValueError(f"Unknown init '{init}'.")

    axes = sampled_axes.clone()
    angles = sampled_angles.clone()
    cz_first = torch.zeros(num_layers, dtype=torch.bool, device=axes.device)

    if structure == STRUCTURE_PLAIN:
        if init == INIT_IDENTITY_BLOCK:
            raise ValueError(
                "identity_block initialization needs the mirrored structure."
            )
    elif structure == STRUCTURE_MIRRORED:
        if block_order not in (ORDER_FORWARD_THEN_ADJOINT, ORDER_ADJOINT_THEN_FORWARD):
            raise ValueError(f"Unknown block_order '{block_order}'.")
        block_length = 2 * block_depth
        for block_index in range(num_blocks):
            start = block_index * block_length
            if block_order == ORDER_FORWARD_THEN_ADJOINT:
                adjoint_layers = range(start + block_depth, start + block_length)
            else:
                adjoint_layers = range(start, start + block_depth)
            for adjoint_layer in adjoint_layers:
                # Layers i and 2L-1-i of a block undo each other.
                forward_layer = start + block_length - 1 - (adjoint_layer - start)
                cz_first[adjoint_layer] = True
                axes[:, adjoint_layer] = axes[:, forward_layer]
                if init == INIT_IDENTITY_BLOCK:
                    angles[:, adjoint_layer] = -angles[:, forward_layer]
    else:
        raise ValueError(f"Unknown structure '{structure}'.")

    if init == INIT_ZEROS:
        angles = torch.zeros_like(angles)
    return LayeredCircuit(
        axes=axes, angles=angles, cz_first=cz_first, angle_scale=angle_scale
    )


def _layer_group_gates(
    circuit: LayeredCircuit,
    layer: int,
    groups: list[list[int]],
    paulis: torch.Tensor,
    *,
    inverse: bool,
) -> list[torch.Tensor]:
    """Return the fused rotation matrix of every qubit group for one layer."""
    angles = circuit.angles[:, layer]
    single_qubit_gates = rotation_gates(
        circuit.axes[:, layer],
        -angles if inverse else angles,
        paulis,
        circuit.angle_scale,
    )
    return [fuse_gates(single_qubit_gates[:, group]) for group in groups]


def run_circuit(
    circuit: LayeredCircuit,
    input_state: torch.Tensor,
    max_fused_qubits: int = MAX_FUSED_QUBITS,
) -> torch.Tensor:
    """Apply every circuit of the batch to its input states.

    The function is plain differentiable torch code, so ``torch.autograd`` can
    differentiate through it when ``circuit.angles`` requires gradients.

    Parameters
    ----------
    circuit : LayeredCircuit
        Circuit batch.
    input_state : torch.Tensor
        Complex tensor ``(trials, 2**qubits, inputs)``.
    max_fused_qubits : int
        Largest number of qubits whose rotations are fused into one matrix
        product. It changes speed only, not the result. Default value is
        ``statevector.MAX_FUSED_QUBITS``.

    Returns
    -------
    torch.Tensor
        Output states, same shape as ``input_state``.
    """
    num_qubits = circuit.num_qubits
    real_dtype = circuit.angles.dtype
    device = input_state.device
    paulis = pauli_matrices(complex_dtype_for(real_dtype), device)
    ladder = cz_ladder_signs(num_qubits, real_dtype, device)[:, None]
    groups = qubit_groups(num_qubits, max_fused_qubits)

    state = input_state
    for layer in range(circuit.num_layers):
        layer_cz_first = bool(circuit.cz_first[layer])
        if layer_cz_first:
            state = state * ladder
        for fused_gates in _layer_group_gates(
            circuit, layer, groups, paulis, inverse=False
        ):
            state = apply_leading_gates(state, fused_gates)
        if not layer_cz_first:
            state = state * ladder
    return state


@torch.no_grad()
def expectation_and_gradient(
    circuit: LayeredCircuit,
    input_state: torch.Tensor,
    observable: torch.Tensor,
    max_fused_qubits: int = MAX_FUSED_QUBITS,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``E = <psi| H |psi>`` and its exact gradient for every trial.

    The gradient is computed by reverse-mode differentiation that exploits
    unitarity (adjoint-state method): after one forward pass the state ``|psi>``
    and the co-state ``|lambda> = H |psi>`` are propagated backwards through the
    inverse gates, and for the gate ``G_k = exp(-i s theta_k V_k)``

        dE / d theta_k = 2 s Im <lambda_k| V_k |psi_k>.

    This is the same derivative that ``torch.autograd`` returns for
    :func:`run_circuit` (checked in ``tests/test_circuits.py``), without storing
    one state per gate.

    Parameters
    ----------
    circuit : LayeredCircuit
        Circuit batch.
    input_state : torch.Tensor
        Complex tensor ``(trials, 2**qubits, 1)``: one input state per trial.
    observable : torch.Tensor
        Diagonal ``(dimension,)`` or dense ``(dimension, dimension)`` observable.
    max_fused_qubits : int
        Largest number of qubits fused into one matrix product (speed only).
        Default value is ``statevector.MAX_FUSED_QUBITS``.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor]
        Expectation values ``(trials,)`` and gradients
        ``(trials, layers, qubits)``.

    Raises
    ------
    ValueError
        If ``input_state`` holds more than one input per trial.
    """
    if input_state.shape[2] != 1:
        raise ValueError(
            "expectation_and_gradient expects one input state per trial, got "
            f"{input_state.shape[2]}."
        )
    num_qubits = circuit.num_qubits
    real_dtype = circuit.angles.dtype
    device = input_state.device
    paulis = pauli_matrices(complex_dtype_for(real_dtype), device)
    ladder = cz_ladder_signs(num_qubits, real_dtype, device)[:, None]
    groups = qubit_groups(num_qubits, max_fused_qubits)

    state = run_circuit(circuit, input_state, max_fused_qubits)
    costate = apply_observable(state, observable)
    expectation = (state.conj() * costate).sum(dim=(1, 2)).real
    gradients = torch.zeros_like(circuit.angles)

    for layer in range(circuit.num_layers - 1, -1, -1):
        layer_cz_first = bool(circuit.cz_first[layer])
        if not layer_cz_first:
            state = state * ladder
            costate = costate * ladder
        inverse_gates = _layer_group_gates(circuit, layer, groups, paulis, inverse=True)
        for group, fused_inverse in zip(groups, inverse_gates):
            # The group is on the leading qubits here. Rotations of one layer
            # act on different qubits and commute, so each matrix element is
            # the same whether or not the other rotations are already undone.
            reduced = leading_reduced_matrix(costate, state, fused_inverse.shape[1])
            matrix_elements = pauli_matrix_elements_from_reduced(
                reduced, circuit.axes[:, layer, group], paulis
            )
            gradients[:, layer, group] = 2 * circuit.angle_scale * matrix_elements.imag
            state = apply_leading_gates(state, fused_inverse)
            costate = apply_leading_gates(costate, fused_inverse)
        if layer_cz_first:
            state = state * ladder
            costate = costate * ladder
    return expectation, gradients


def zero_state(
    num_trials: int, num_qubits: int, real_dtype: torch.dtype, device: torch.device
) -> torch.Tensor:
    """Return ``|0...0>`` for every trial.

    Parameters
    ----------
    num_trials : int
        Number of trials.
    num_qubits : int
        Number of qubits.
    real_dtype : torch.dtype
        Real dtype of the simulation.
    device : torch.device
        Device of the simulation.

    Returns
    -------
    torch.Tensor
        Complex tensor ``(num_trials, 2**num_qubits, 1)``.
    """
    state = torch.zeros(
        (num_trials, 2**num_qubits, 1),
        dtype=complex_dtype_for(real_dtype),
        device=device,
    )
    state[:, 0, :] = 1
    return state


def product_ry_state(
    num_trials: int,
    num_qubits: int,
    ry_angle: float,
    real_dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    """Return ``RY(ry_angle)^{(x) n} |0>`` for every trial.

    ``RY(a) = exp(-i a Y / 2)``, so each qubit is
    ``cos(a/2) |0> + sin(a/2) |1>``. McClean et al. use ``a = pi/4`` as the
    first layer of their circuits; Grant et al. write the same input as
    ``sqrt(H)^{(x) n} |0>`` (an inferred reading).

    Parameters
    ----------
    num_trials : int
        Number of trials.
    num_qubits : int
        Number of qubits.
    ry_angle : float
        Rotation angle ``a``.
    real_dtype : torch.dtype
        Real dtype of the simulation.
    device : torch.device
        Device of the simulation.

    Returns
    -------
    torch.Tensor
        Complex tensor ``(num_trials, 2**num_qubits, 1)``.
    """
    single_qubit = torch.tensor(
        [math.cos(ry_angle / 2), math.sin(ry_angle / 2)],
        dtype=real_dtype,
        device=device,
    )
    amplitudes = single_qubit
    for _ in range(num_qubits - 1):
        amplitudes = torch.kron(amplitudes, single_qubit)
    state = amplitudes.to(complex_dtype_for(real_dtype))
    return state[None, :, None].expand(num_trials, -1, 1).clone()


def sqrt_hadamard_state(
    num_trials: int, num_qubits: int, real_dtype: torch.dtype, device: torch.device
) -> torch.Tensor:
    """Return ``sqrt(H)^{(x) n} |0>`` for every trial.

    This is the input state written in Grant et al., Sec. 4.1, read literally:
    the principal square root of the Hadamard gate,
    ``sqrt(H) = ((1 + i) I + (1 - i) H) / 2``, applied to every qubit. Each
    qubit then has the Bloch vector ``(1/2, -1/sqrt(2), 1/2)``. With this state
    and half-angle rotations the analytic first-gate variance of an identity
    block is 0.0220, the level of the paper's Fig. 1(a).

    Parameters
    ----------
    num_trials : int
        Number of trials.
    num_qubits : int
        Number of qubits.
    real_dtype : torch.dtype
        Real dtype of the simulation.
    device : torch.device
        Device of the simulation.

    Returns
    -------
    torch.Tensor
        Complex tensor ``(num_trials, 2**num_qubits, 1)``.
    """
    complex_dtype = complex_dtype_for(real_dtype)
    hadamard = torch.tensor(
        [[1, 1], [1, -1]], dtype=complex_dtype, device=device
    ) / math.sqrt(2)
    identity = torch.eye(2, dtype=complex_dtype, device=device)
    sqrt_hadamard = ((1 + 1j) * identity + (1 - 1j) * hadamard) / 2
    single_qubit = sqrt_hadamard[:, 0]
    amplitudes = single_qubit
    for _ in range(num_qubits - 1):
        amplitudes = torch.kron(amplitudes, single_qubit)
    return amplitudes[None, :, None].expand(num_trials, -1, 1).clone()


def random_layers_state(
    num_trials: int,
    num_qubits: int,
    num_layers: int,
    angle_scale: float,
    generator: torch.Generator,
    real_dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    """Return ``B |0>`` with ``B`` a fixed random layered circuit per trial.

    Grant et al., Sec. 4.3: the VQE input is ``B |0>``, where ``B`` is 7 layers
    of random single-qubit rotations and controlled-Z gates that are never
    trained. A new ``B`` is drawn for every trial.

    Parameters
    ----------
    num_trials : int
        Number of trials.
    num_qubits : int
        Number of qubits.
    num_layers : int
        Number of layers of ``B``.
    angle_scale : float
        Rotation convention, as in :class:`LayeredCircuit`.
    generator : torch.Generator
        CPU generator used for the axes and angles of ``B``.
    real_dtype : torch.dtype
        Real dtype of the simulation.
    device : torch.device
        Device of the simulation.

    Returns
    -------
    torch.Tensor
        Complex tensor ``(num_trials, 2**num_qubits, 1)``.
    """
    axes = sample_rotation_axes(num_trials, num_layers, num_qubits, generator)
    angles = sample_uniform_angles(
        num_trials, num_layers, num_qubits, generator, real_dtype
    )
    preparation = LayeredCircuit(
        axes=axes.to(device),
        angles=angles.to(device),
        cz_first=torch.zeros(num_layers, dtype=torch.bool, device=device),
        angle_scale=angle_scale,
    )
    with torch.no_grad():
        return run_circuit(
            preparation, zero_state(num_trials, num_qubits, real_dtype, device)
        )
