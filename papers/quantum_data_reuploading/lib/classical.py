"""Classical comparison model for the fair-baseline control (Phase 5).

This is an independent control, not part of the paper's reproduction. It answers one
question: how well does a small classical network do on the paper's tasks when it is
given the exact classical description of each input state, with a trainable-parameter
count matched to the re-uploading model at the same number of layers?

The input description is the generalized Bloch vector of Eq. (10),
``lambda_alpha = tr(rho W_alpha)`` for the ``d^2 - 1`` generalized Pauli matrices
``W_alpha`` (3 features for one qubit, 15 for two). It carries exactly the information
in the density matrix. A quantum-input model is not given this as classical numbers, so
this model is an oracle-feature ceiling, not an advantage test.
"""

from __future__ import annotations

import math

import torch
from torch import nn

from .theory import generalized_pauli


def gate_model_parameter_count(input_dimension: int, layers: int) -> int:
    """Return the trainable-parameter count of the full re-uploading model.

    ``layers`` Hermitian generators of size ``2 d`` (``(2 d)^2`` real parameters each)
    plus the three readout weights and the bias.

    Parameters
    ----------
    input_dimension : int
        Input Hilbert-space dimension ``d``.
    layers : int
        Number of layers ``L``.

    Returns
    -------
    int
        ``L (2 d)^2 + 4``.
    """
    return layers * (2 * input_dimension) ** 2 + 4


def matched_hidden_width(feature_count: int, target_parameters: int) -> int:
    """Return the hidden width whose one-hidden-layer parameter count is closest.

    The network ``Linear(f, h) -> tanh -> Linear(h, 1)`` has ``(f + 2) h + 1``
    parameters.

    Parameters
    ----------
    feature_count : int
        Number of input features ``f``.
    target_parameters : int
        Parameter count to match.

    Returns
    -------
    int
        Hidden width ``h >= 1`` minimizing ``abs((f + 2) h + 1 - target_parameters)``.
        Ties go to the smaller width.
    """
    candidates = range(1, target_parameters + 1)
    return min(
        candidates,
        key=lambda h: (abs((feature_count + 2) * h + 1 - target_parameters), h),
    )


class ClassicalMLP(nn.Module):
    """One-hidden-layer tanh network on exact generalized-Bloch features.

    Parameters
    ----------
    input_dimension : int
        Input Hilbert-space dimension ``d = 2 ** n``.
    layers : int
        Number of layers ``L`` of the re-uploading model whose parameter count this
        network matches; it does not mean network depth.
    dtype : torch.dtype
        Real dtype of the parameters.

    Raises
    ------
    ValueError
        If ``input_dimension`` is not a power of two.
    """

    def __init__(self, input_dimension: int, layers: int, dtype: torch.dtype):
        super().__init__()
        qubits = round(math.log2(input_dimension))
        if 2**qubits != input_dimension:
            raise ValueError(
                f"input_dimension must be a power of two, got {input_dimension}."
            )
        self.input_dimension = input_dimension
        self.feature_count = input_dimension**2 - 1
        self.target_parameters = gate_model_parameter_count(input_dimension, layers)
        self.hidden_width = matched_hidden_width(
            self.feature_count, self.target_parameters
        )
        paulis = torch.stack(
            [
                generalized_pauli(index, qubits, dtype)
                for index in range(1, input_dimension**2)
            ]
        )
        self.register_buffer("paulis", paulis, persistent=False)
        self.network = nn.Sequential(
            nn.Linear(self.feature_count, self.hidden_width, dtype=dtype),
            nn.Tanh(),
            nn.Linear(self.hidden_width, 1, dtype=dtype),
        )

    def features(self, input_states: torch.Tensor) -> torch.Tensor:
        """Return ``lambda_alpha = tr(rho W_alpha)`` for a batch of density matrices.

        Parameters
        ----------
        input_states : torch.Tensor
            Density matrices of shape ``(N, d, d)``.

        Returns
        -------
        torch.Tensor
            Real features of shape ``(N, d^2 - 1)``.
        """
        paulis = self.paulis.to(input_states.dtype)
        features = torch.einsum("nij,aji->na", input_states, paulis).real
        return features.to(self.network[0].weight.dtype)

    def forward(self, input_states: torch.Tensor) -> torch.Tensor:
        """Evaluate the network on a batch of density matrices.

        Parameters
        ----------
        input_states : torch.Tensor
            Density matrices of shape ``(N, d, d)``.

        Returns
        -------
        torch.Tensor
            Real outputs of shape ``(N,)``.
        """
        return self.network(self.features(input_states)).squeeze(-1)

    def parameter_count(self) -> int:
        """Return the number of trainable real parameters."""
        return sum(parameter.numel() for parameter in self.parameters())
