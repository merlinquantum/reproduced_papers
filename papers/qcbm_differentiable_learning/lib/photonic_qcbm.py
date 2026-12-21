"""Dual-rail photonic Born machine built with MerLin (Phase 4 adaptation, not the paper's circuit).

Mapping. Each qubit of the paper's n-qubit register becomes a pair of optical modes
(dual-rail): one photon in mode ``2i`` encodes bit 0 and one photon in mode ``2i + 1``
encodes bit 1, with qubit 0 the most significant bit as in ``lib/qcbm.py``. The paper's
``Rz Rx Rz`` plus CNOT layers are replaced by a trainable universal interferometer
(``CircuitBuilder.add_entangling_layer``) on all ``2n`` modes. The output distribution is
read in ``ComputationSpace.DUAL_RAIL``: the outcomes that have exactly one photon in each
mode pair, renormalised (post-selection). Gate-level structure (Chow-Liu CNOT layout,
pi/2 parameter shifts) is not translated.
"""

from __future__ import annotations

import logging

import merlin as ml
import numpy as np
import torch

logger = logging.getLogger(__name__)


class _LayerWithParameters(torch.autograd.Function):
    """Run a MerLin layer at an explicit flat parameter vector, differentiably.

    ``torch.func.functional_call`` does not reach the phases of a ``QuantumLayer`` (the layer
    reads its own cached parameters), so the vector is written into the layer's parameters and
    the vector-Jacobian product is taken with respect to those parameters.
    """

    @staticmethod
    def forward(ctx, theta_row: torch.Tensor, circuit: DualRailPhotonicCircuit):
        parameters = list(circuit.layer.parameters())
        with torch.no_grad():
            offset = 0
            for parameter in parameters:
                parameter.copy_(
                    theta_row[offset : offset + parameter.numel()].reshape(
                        parameter.shape
                    )
                )
                offset += parameter.numel()
        with torch.enable_grad():
            output = circuit.layer().reshape(-1)
        ctx.output, ctx.parameters = output, parameters
        return output.detach()

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        gradients = torch.autograd.grad(ctx.output, ctx.parameters, grad_output)
        return torch.cat([g.reshape(-1) for g in gradients]), None


class DualRailPhotonicCircuit:
    """Differentiable output distribution of a dual-rail photonic circuit over ``2**n`` bit strings.

    It exposes the same members as ``QcbmCircuit`` that the objective and optimizers use:
    ``num_parameters``, ``depth``, ``dtype``, ``device``, ``probabilities`` and
    ``initial_parameters``.

    Parameters
    ----------
    num_qubits : int
        Number of dual-rail pairs ``n``; the circuit has ``2 n`` modes and ``n`` photons.
    num_layers : int
        Number of stacked trainable interferometers (``add_entangling_layer`` calls).
    dtype : torch.dtype
        Real dtype of the simulation. Default value is torch.float64.
    device : str
        Torch device. Default value is "cpu".
    """

    gradient_estimator = "autograd_jacobian"

    def __init__(
        self,
        num_qubits: int,
        num_layers: int,
        dtype: torch.dtype = torch.float64,
        device: str = "cpu",
    ) -> None:
        if num_layers < 1:
            raise ValueError("num_layers must be at least 1")
        self.num_qubits = num_qubits
        self.depth = num_layers
        self.dtype = dtype
        self.device = device
        self.num_modes = 2 * num_qubits
        self.num_photons = num_qubits
        # Dual-rail input state: one photon in the first mode of every pair.
        self.input_state = [1, 0] * num_qubits
        self.layer = self._build_layer(ml.ComputationSpace.DUAL_RAIL)
        self.num_parameters = int(sum(p.numel() for p in self.layer.parameters()))
        if self.layer.output_size != 2**num_qubits:
            raise ValueError(
                f"dual-rail output size {self.layer.output_size} != 2**{num_qubits}"
            )

    def _build_layer(self, computation_space: ml.ComputationSpace) -> ml.QuantumLayer:
        builder = ml.CircuitBuilder(n_modes=self.num_modes)
        for _ in range(self.depth):
            builder.add_entangling_layer()
        layer = ml.QuantumLayer(
            builder=builder,
            input_state=self.input_state,
            n_photons=self.num_photons,
            measurement_strategy=ml.MeasurementStrategy.probs(
                computation_space=computation_space
            ),
            dtype=self.dtype,
        )
        return layer.to(self.device)

    def probabilities(self, thetas: torch.Tensor) -> torch.Tensor:
        """Output distributions for parameter vectors of shape ``(B, P)``; returns ``(B, 2**n)``."""
        rows = [
            _LayerWithParameters.apply(row.to(self.dtype).to(self.device), self)
            for row in thetas
        ]
        return torch.stack(rows).to(self.dtype)

    def postselection_probability(self, theta: np.ndarray) -> float:
        """Probability that all ``n`` photons end in distinct modes with one per dual-rail pair.

        Computed from the unbunched (threshold-detection) distribution of a second layer
        sharing the parameter values: the total probability of the outcomes that form a valid
        dual-rail code word.
        """
        unbunched = self._build_layer(ml.ComputationSpace.UNBUNCHED)
        theta_tensor = torch.as_tensor(theta, dtype=self.dtype, device=self.device)
        with torch.no_grad():
            offset = 0
            for parameter in unbunched.parameters():
                parameter.copy_(
                    theta_tensor[offset : offset + parameter.numel()].reshape(
                        parameter.shape
                    )
                )
                offset += parameter.numel()
            probabilities = unbunched().reshape(-1)
        valid = [
            all(
                key[2 * pair] + key[2 * pair + 1] == 1
                for pair in range(self.num_qubits)
            )
            for key in unbunched.output_keys
        ]
        return float(probabilities[torch.as_tensor(valid)].sum())

    def initial_parameters(
        self, rng: np.random.Generator, initialization: str
    ) -> np.ndarray:
        """Phases drawn uniformly from ``[0, 2 pi)``, the initialization used for the qubit circuit."""
        if initialization != "uniform_0_2pi":
            raise ValueError(f"Unknown initialization {initialization!r}")
        return rng.uniform(0.0, 2.0 * np.pi, size=self.num_parameters)
