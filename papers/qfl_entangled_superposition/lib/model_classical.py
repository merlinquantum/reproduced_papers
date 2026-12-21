"""Classical slimmable baseline with 36 parameters. Not part of the paper.

Phase 5 fair classical control (plan: ``configs/sweeps/phase5_comparison_PLAN.md``). It answers
whether the federated, superposition-coded, multi-depth scheme needs the
quantum model at this capacity.

* Fixed encoder with the same data access as the gate model: for every image
  row ``q`` the Bloch vector ``b_q`` of ``Rx(pi p3) Rz(pi p2) Ry(pi p1)
  Rx(pi p0)|0>``. The 12 numbers fully describe the gate model's encoded
  product state.
* Block ``l`` has 12 weights ``w_l`` of shape ``(4, 3)``. In the order of the
  CU ring (control ``q``, target ``q+1 mod 4``):
  ``b_{q+1} <- b_{q+1} + tanh(w_{l,q} . b_q) * b_q``. Zero weights give the
  identity, as a CU gate at zero, so depth ``l`` is a prefix sub-model.
* Readout after block ``l``: ``a * tanh(b_{c,z})`` for ``c = 0..3``, the
  counterpart of ``a <Z_c>``.

Fidelity and entanglement entropy are quantum-state quantities and are not
defined here (``has_quantum_state = False``).
"""

from __future__ import annotations

import math

import torch

from .simulator import (
    NUM_QUBITS,
    PIXEL_MAPPINGS,
    complex_dtype_for,
    pixels_per_qubit,
    rx_matrix,
    ry_matrix,
    rz_matrix,
)

CLASSICAL_ARCHITECTURES = ("ring_residual",)
INITIALISATIONS = ("uniform", "normal")
FEATURES_PER_UNIT = 3


def bloch_features(
    images: torch.Tensor, dtype: torch.dtype, pixel_mapping: str = "rows"
) -> torch.Tensor:
    """Bloch vectors of the gate model's encoded single-qubit states.

    Parameters
    ----------
    images : torch.Tensor
        Shape ``(B, 4, 4)``, values in ``[0, 1]``.
    dtype : torch.dtype
        Real output dtype.
    pixel_mapping : str
        ``"rows"`` or ``"quadrants"`` (see ``simulator.pixels_per_qubit``).
        Default value is "rows".

    Returns
    -------
    torch.Tensor
        Shape ``(B, 4, 3)``: ``[:, q]`` is ``(<X>, <Y>, <Z>)`` of qubit ``q``.
    """
    complex_dtype = complex_dtype_for(dtype)
    angles = math.pi * pixels_per_qubit(images.to(dtype), pixel_mapping)
    vectors = []
    for qubit in range(NUM_QUBITS):
        # Same rotation order as simulator.encode_images.
        gate = (
            rx_matrix(angles[:, qubit, 3], complex_dtype)
            @ rz_matrix(angles[:, qubit, 2], complex_dtype)
            @ ry_matrix(angles[:, qubit, 1], complex_dtype)
            @ rx_matrix(angles[:, qubit, 0], complex_dtype)
        )
        amplitude_0, amplitude_1 = gate[:, 0, 0], gate[:, 1, 0]
        coherence = amplitude_0.conj() * amplitude_1
        vectors.append(
            torch.stack(
                [
                    2 * coherence.real,
                    2 * coherence.imag,
                    amplitude_0.abs() ** 2 - amplitude_1.abs() ** 2,
                ],
                dim=1,
            )
        )
    return torch.stack(vectors, dim=1).to(dtype)


class ClassicalSlimmableNet:
    """Stateless classical slimmable network with the interface of ``SlimmableQNN``.

    Parameters
    ----------
    architecture : str
        Only ``"ring_residual"``.
    num_layers : int
        Number of blocks ``L``.
    observable_scale : float
        Logit scale ``a``.
    dtype : torch.dtype
        Real dtype. Default value is ``torch.float32``.
    init : str
        ``"uniform"`` (``U[0, init_scale)``) or ``"normal"``
        (``N(0, init_scale**2)``). Default value is "normal".
    init_scale : float
        Scale of the initial weights. Default value is 0.1.
    pixel_mapping : str
        Pixel grouping of the fixed encoder. Default value is "rows".

    Raises
    ------
    ValueError
        If an option is unknown or ``num_layers`` is below 1.
    """

    has_quantum_state = False

    def __init__(
        self,
        architecture: str,
        num_layers: int,
        observable_scale: float,
        dtype: torch.dtype = torch.float32,
        init: str = "normal",
        init_scale: float = 0.1,
        pixel_mapping: str = "rows",
    ):
        if architecture not in CLASSICAL_ARCHITECTURES:
            raise ValueError(
                f"Unknown classical architecture '{architecture}'; use {CLASSICAL_ARCHITECTURES}"
            )
        if num_layers < 1:
            raise ValueError("num_layers must be at least 1")
        if init not in INITIALISATIONS:
            raise ValueError(f"Unknown init '{init}'; use {INITIALISATIONS}")
        if pixel_mapping not in PIXEL_MAPPINGS:
            raise ValueError(
                f"Unknown pixel_mapping '{pixel_mapping}'; use {PIXEL_MAPPINGS}"
            )
        self.architecture = architecture
        self.num_layers = num_layers
        self.observable_scale = observable_scale
        self.dtype = dtype
        self.init = init
        self.init_scale = init_scale
        self.pixel_mapping = pixel_mapping

    @property
    def parameter_shape(self) -> tuple[int, int, int]:
        """Shape ``(L, 4, 3)``; row ``l`` holds the weights of block ``l+1``."""
        return (self.num_layers, NUM_QUBITS, FEATURES_PER_UNIT)

    def initial_parameters(self, generator: torch.Generator) -> torch.Tensor:
        """Draw initial weights (same distributions as ``SlimmableQNN``)."""
        draw = torch.rand if self.init == "uniform" else torch.randn
        return draw(self.parameter_shape, generator=generator, dtype=self.dtype) * (
            self.init_scale
        )

    def states_per_depth(
        self, parameters: torch.Tensor, images: torch.Tensor
    ) -> list[torch.Tensor]:
        """Return the hidden vectors ``(B, 4, 3)`` after blocks ``1..L``."""
        units = list(
            bloch_features(images, self.dtype, self.pixel_mapping).unbind(dim=1)
        )
        states = []
        for layer in range(self.num_layers):
            for control in range(NUM_QUBITS):
                target = (control + 1) % NUM_QUBITS
                gate = torch.tanh(units[control] @ parameters[layer, control])
                units[target] = units[target] + gate.unsqueeze(1) * units[control]
            states.append(torch.stack(units, dim=1))
        return states

    def logits_from_states(self, states: list[torch.Tensor]) -> list[torch.Tensor]:
        """Return ``a * tanh(b_{c,z})`` for class units ``c = 0..3``."""
        return [self.observable_scale * torch.tanh(state[:, :, 2]) for state in states]
