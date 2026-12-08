"""Seeded construction of the circuits and input states shared by experiments."""

from __future__ import annotations

from typing import Any

import torch

from .circuits import (
    LayeredCircuit,
    build_circuit,
    product_ry_state,
    random_layers_state,
    sample_rotation_axes,
    sample_uniform_angles,
    sqrt_hadamard_state,
)
from .statevector import complex_dtype_for

# Offsets added to ``seed + SEED_STRIDE * repetition`` so that the three random
# streams of one repetition never share a seed.
SEED_STRIDE = 1000
STRUCTURE_STREAM = 0
ANGLE_STREAM = 1
DATA_STREAM = 2


def stream_generator(seed: int, repetition: int, stream: int) -> torch.Generator:
    """Return the CPU generator of one random stream of one repetition.

    Every arm of a repetition is built from generators with the same seeds, so
    all arms share the rotation axes, the sampled angles, the state-preparation
    circuits and the data order; only the initialization rule differs.

    Parameters
    ----------
    seed : int
        Base seed of the run (``cfg["seed"]``).
    repetition : int
        Zero-based index of the independent repetition.
    stream : int
        ``STRUCTURE_STREAM`` (axes and state preparation), ``ANGLE_STREAM``
        (sampled angles) or ``DATA_STREAM`` (image choice and data order).

    Returns
    -------
    torch.Generator
        Freshly seeded CPU generator.
    """
    return torch.Generator().manual_seed(seed + SEED_STRIDE * repetition + stream)


def build_arm_circuit(
    arm_cfg: dict[str, Any],
    circuit_cfg: dict[str, Any],
    num_trials: int,
    num_qubits: int,
    seed: int,
    repetition: int,
    real_dtype: torch.dtype,
    device: torch.device,
) -> LayeredCircuit:
    """Build the circuit batch of one arm for one repetition.

    Parameters
    ----------
    arm_cfg : dict
        ``{"name": ..., "structure": "plain" | "mirrored", "init":
        "identity_block" | "random" | "zeros"}``.
    circuit_cfg : dict
        Needs ``num_blocks``, ``block_depth``, ``angle_scale`` and
        ``block_order``.
    num_trials : int
        Number of independent circuits.
    num_qubits : int
        Number of qubits.
    seed : int
        Base seed of the run.
    repetition : int
        Zero-based repetition index.
    real_dtype : torch.dtype
        Real dtype of the simulation.
    device : torch.device
        Device of the simulation.

    Returns
    -------
    LayeredCircuit
        Circuit batch on ``device``.
    """
    num_blocks = int(circuit_cfg["num_blocks"])
    block_depth = int(circuit_cfg["block_depth"])
    num_layers = 2 * num_blocks * block_depth
    sampled_axes = sample_rotation_axes(
        num_trials,
        num_layers,
        num_qubits,
        stream_generator(seed, repetition, STRUCTURE_STREAM),
    )
    sampled_angles = sample_uniform_angles(
        num_trials,
        num_layers,
        num_qubits,
        stream_generator(seed, repetition, ANGLE_STREAM),
        real_dtype,
    )
    return build_circuit(
        structure=arm_cfg["structure"],
        init=arm_cfg["init"],
        num_blocks=num_blocks,
        block_depth=block_depth,
        sampled_axes=sampled_axes.to(device),
        sampled_angles=sampled_angles.to(device),
        angle_scale=float(circuit_cfg["angle_scale"]),
        block_order=circuit_cfg["block_order"],
    )


def build_fixed_input_state(
    input_cfg: dict[str, Any],
    num_trials: int,
    num_qubits: int,
    angle_scale: float,
    seed: int,
    repetition: int,
    real_dtype: torch.dtype,
    device: torch.device,
    amplitudes: torch.Tensor | None = None,
) -> torch.Tensor:
    """Build the input state that stays fixed for each trial.

    Parameters
    ----------
    input_cfg : dict
        One of ``{"kind": "sqrt_hadamard"}`` (the paper's product input),
        ``{"kind": "product_ry", "ry_angle": a}``,
        ``{"kind": "random_layers", "num_layers": k}`` (the fixed circuit ``B``
        of the VQE experiment) or ``{"kind": "mnist_amplitude"}`` (one random
        image of ``amplitudes`` per trial).
    num_trials : int
        Number of trials.
    num_qubits : int
        Number of qubits.
    angle_scale : float
        Rotation convention used for ``random_layers``.
    seed : int
        Base seed of the run.
    repetition : int
        Zero-based repetition index.
    real_dtype : torch.dtype
        Real dtype of the simulation.
    device : torch.device
        Device of the simulation.
    amplitudes : torch.Tensor | None
        Real tensor ``(images, 2**num_qubits)``; required for
        ``mnist_amplitude``. Default value is None.

    Returns
    -------
    torch.Tensor
        Complex tensor ``(num_trials, 2**num_qubits, 1)``.

    Raises
    ------
    ValueError
        If the kind is unknown or ``amplitudes`` is missing when required.
    """
    kind = input_cfg["kind"]
    if kind == "sqrt_hadamard":
        return sqrt_hadamard_state(num_trials, num_qubits, real_dtype, device)
    if kind == "product_ry":
        return product_ry_state(
            num_trials, num_qubits, float(input_cfg["ry_angle"]), real_dtype, device
        )
    if kind == "random_layers":
        # A separate generator from the ansatz axes, so the state preparation
        # does not depend on the ansatz depth.
        preparation_generator = torch.Generator().manual_seed(
            seed + SEED_STRIDE * repetition + STRUCTURE_STREAM + 500
        )
        return random_layers_state(
            num_trials,
            num_qubits,
            int(input_cfg["num_layers"]),
            angle_scale,
            preparation_generator,
            real_dtype,
            device,
        )
    if kind == "mnist_amplitude":
        if amplitudes is None:
            raise ValueError("mnist_amplitude input needs the amplitude dataset.")
        image_indices = torch.randint(
            0,
            amplitudes.shape[0],
            (num_trials,),
            generator=stream_generator(seed, repetition, DATA_STREAM),
        )
        return (
            amplitudes[image_indices][:, :, None]
            .to(device)
            .to(complex_dtype_for(real_dtype))
        )
    raise ValueError(f"Unknown input state kind '{kind}'.")
