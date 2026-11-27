"""Trainable classifiers for Fig. 2d (quantum) and the fair classical baseline.

Quantum model (Fig. 2d; architecture not stated in the paper, see LOG.md):
angle encoding (Eq. 3) of ``n`` PCA features into ``n`` qubits, then
``depth`` brickwork layers of general nearest-neighbour two-qubit unitaries
``exp(-i H)`` with ``H`` Hermitian from 16 real parameters (the trainable
counterpart of the random brickwork of Fig. 2c), then ``y = <Z_0>``.

Classical models output ``tanh(f(x))`` so that all models share the paper's
loss ``l = -y(x) y_theta(x)`` (Eq. 6) and the sign rule of Eq. 7.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from .circuits import Circuit, GateOp, brickwork_bonds
from .encodings import angle_encoding
from .statevector import (
    apply_two_qubit_gate,
    haar_unitary,
    product_state,
    z0_expectation,
)


def hermitian_from_params(params: torch.Tensor) -> torch.Tensor:
    """Map ``(..., 16)`` real parameters to ``(..., 4, 4)`` Hermitian matrices."""
    real = torch.zeros(
        *params.shape[:-1], 4, 4, dtype=params.dtype, device=params.device
    )
    imag = torch.zeros_like(real)
    upper = torch.triu_indices(4, 4, 1, device=params.device)
    diagonal = torch.arange(4, device=params.device)
    real[..., diagonal, diagonal] = params[..., :4]
    real[..., upper[0], upper[1]] = params[..., 4:10]
    imag[..., upper[0], upper[1]] = params[..., 10:16]
    real = (
        real
        + real.transpose(-1, -2)
        - torch.diag_embed(real.diagonal(dim1=-2, dim2=-1))
    )
    imag = imag - imag.transpose(-1, -2)
    return torch.complex(real, imag)


def params_from_unitary(unitaries: torch.Tensor) -> torch.Tensor:
    """Inverse of ``matrix_exp(-1j * hermitian_from_params(p))`` for ``(..., 4, 4)`` unitaries.

    Uses ``U = V diag(e^{i phi}) V^{-1}`` so ``H = V diag(-phi) V^{-1}`` (principal
    branch); Haar-random unitaries have distinct eigenvalues almost surely.
    """
    eigenvalues, vectors = torch.linalg.eig(unitaries)
    phases = torch.angle(eigenvalues)
    hamiltonian = (
        vectors
        @ torch.diag_embed(-phases.to(vectors.dtype))
        @ torch.linalg.inv(vectors)
    )
    hamiltonian = (hamiltonian + hamiltonian.conj().transpose(-1, -2)) / 2
    upper = torch.triu_indices(4, 4, 1)
    diagonal = torch.arange(4)
    return torch.cat(
        [
            hamiltonian.real[..., diagonal, diagonal],
            hamiltonian.real[..., upper[0], upper[1]],
            hamiltonian.imag[..., upper[0], upper[1]],
        ],
        -1,
    ).to(torch.float64)


class QuantumBrickworkClassifier(nn.Module):
    """Angle-encoded brickwork classifier with ``y = <Z_0>``.

    Parameters
    ----------
    n_qubits : int
        Number of qubits (= PCA features).
    depth : int
        Number of brickwork layers.
    init_scale : float
        Standard deviation of the Gaussian initial generator parameters
        (``init = "gaussian"``); ignored for ``init = "haar"``.
    generator : torch.Generator
        Seeded generator for initialisation.
    init : str
        ``"gaussian"``: generators with i.i.d. ``N(0, init_scale^2)`` entries
        (``init_scale`` 0.1 starts near the identity). ``"haar"``: every gate
        starts as a Haar-random SU(4) drawn exactly like
        :func:`lib.circuits.haar_brickwork` (same calls, same order), so with
        the same generator state the untrained classifier *is* the Fig. 2c
        random circuit. Default value is ``"gaussian"``.
    checkpoint_layers : bool
        Recompute layer activations in the backward pass to save memory.
        Default value is ``True``.
    """

    def __init__(
        self,
        n_qubits: int,
        depth: int,
        init_scale: float,
        generator: torch.Generator,
        init: str = "gaussian",
        checkpoint_layers: bool = True,
    ) -> None:
        super().__init__()
        self.n_qubits = n_qubits
        self.depth = depth
        self.checkpoint_layers = checkpoint_layers
        self.bonds = [brickwork_bonds(n_qubits, layer) for layer in range(depth)]
        n_gates = sum(len(bonds) for bonds in self.bonds)
        if init == "gaussian":
            initial = init_scale * torch.randn(
                n_gates, 16, generator=generator, dtype=torch.float64
            )
        elif init == "haar":
            # One haar_unitary(1, 4) call per gate in layer/bond order, matching
            # haar_brickwork(n_qubits, depth, ensemble_size=1, generator).
            gates = torch.cat(
                [haar_unitary(1, 4, generator) for bonds in self.bonds for _ in bonds]
            )
            initial = params_from_unitary(gates)
        else:
            raise ValueError(f"Unknown classifier init '{init}'")
        self.generator_params = nn.Parameter(initial)

    def parameter_count(self) -> int:
        """Number of trainable real parameters."""
        return self.generator_params.numel()

    def gate_matrices(self) -> torch.Tensor:
        """Two-qubit unitaries ``exp(-i H)``, shape ``(n_gates, 4, 4)``."""
        return torch.linalg.matrix_exp(
            -1j * hermitian_from_params(self.generator_params)
        )

    def _apply_layer(
        self, states: torch.Tensor, gates: torch.Tensor, layer: int, offset: int
    ) -> torch.Tensor:
        for position, bond in enumerate(self.bonds[layer]):
            states = apply_two_qubit_gate(
                states, gates[offset + position][None], bond, self.n_qubits
            )
        return states

    def forward(self, angles: torch.Tensor) -> torch.Tensor:
        """Return ``y_theta(x)`` for angles ``(B, n)``, shape ``(B,)``."""
        states = product_state(angle_encoding(angles))[None]
        gates = self.gate_matrices()
        offset = 0
        for layer in range(self.depth):
            if self.checkpoint_layers and self.training:
                states = checkpoint(
                    self._apply_layer, states, gates, layer, offset, use_reentrant=False
                )
            else:
                states = self._apply_layer(states, gates, layer, offset)
            offset += len(self.bonds[layer])
        return z0_expectation(states, self.n_qubits)[0]

    def frozen_circuit(self, ensemble: int) -> Circuit:
        """Detached circuit with the gates repeated over an ensemble axis of size ``ensemble``."""
        gates = self.gate_matrices().detach()
        circuit: Circuit = []
        offset = 0
        for layer in range(self.depth):
            circuit.append(
                [
                    GateOp(
                        (bond, bond + 1),
                        gates[offset + position].expand(ensemble, 4, 4),
                    )
                    for position, bond in enumerate(self.bonds[layer])
                ]
            )
            offset += len(self.bonds[layer])
        return circuit


class ClassicalClassifier(nn.Module):
    """Logistic regression (``hidden_units = 0``) or one-hidden-layer tanh MLP.

    Parameters
    ----------
    n_features : int
        Input dimension.
    hidden_units : int
        Hidden width; ``0`` gives logistic regression.
    """

    def __init__(self, n_features: int, hidden_units: int) -> None:
        super().__init__()
        if hidden_units == 0:
            self.network = nn.Linear(n_features, 1, dtype=torch.float64)
        else:
            self.network = nn.Sequential(
                nn.Linear(n_features, hidden_units, dtype=torch.float64),
                nn.Tanh(),
                nn.Linear(hidden_units, 1, dtype=torch.float64),
            )

    def parameter_count(self) -> int:
        """Number of trainable real parameters."""
        return sum(parameter.numel() for parameter in self.parameters())

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Return ``tanh(f(x))`` in ``(-1, 1)``, shape ``(B,)``."""
        return torch.tanh(self.network(features)).squeeze(-1)


def matched_hidden_units(n_features: int, target_parameters: int) -> int:
    """Hidden width whose MLP parameter count ``(n + 2) h + 1`` is closest to the target."""
    return max(1, round((target_parameters - 1) / (n_features + 2)))


def paper_loss(predictions: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Eq. 6: mean of ``-y(x) y_theta(x)`` over the batch."""
    return -(labels * predictions).mean()
