"""Classical networks: the feature-adaptation network and the NN baselines.

- ``EmbeddingNetwork``: ``d_raw -> d`` with a sigmoid output (the paper's shallow
  "neural network", no hidden layer). For Fig. 9 the hidden layers are ReLU
  (reference ``make_mlp`` / ``QuantumKernelLayeredNN``).
- ``PaperNNClassifier``: the paper's standalone NN baseline, reference
  ``SimpleLinearModel``: ``Linear(d_raw, d)`` -> sigmoid -> ``Linear(d, classes)``
  -> sigmoid, trained with cross-entropy on the sigmoid outputs.
- ``MLPClassifier``: the same widths with logits (no output sigmoid), used for
  the properly trained fair baseline B2.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn


class EmbeddingNetwork(nn.Module):
    """Map raw features to circuit parameters in [0, 1].

    Parameters
    ----------
    input_dim : int
        Number of raw features ``d_raw``.
    output_dim : int
        Number of circuit parameters ``d = 2 N_TBU``.
    hidden_dims : sequence of int
        Hidden-layer widths (ReLU). Empty for the paper's model. Default value is
        ``()``.
    """

    def __init__(
        self, input_dim: int, output_dim: int, hidden_dims: Sequence[int] = ()
    ):
        super().__init__()
        layers: list[nn.Module] = []
        previous = input_dim
        for width in hidden_dims:
            layers += [nn.Linear(previous, width), nn.ReLU()]
            previous = width
        layers += [nn.Linear(previous, output_dim), nn.Sigmoid()]
        self.network = nn.Sequential(*layers)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.network(features)


class PaperNNClassifier(nn.Module):
    """Reference ``SimpleLinearModel`` (sigmoid hidden layer and sigmoid outputs)."""

    def __init__(self, input_dim: int, hidden_dim: int, n_classes: int):
        super().__init__()
        self.hidden = nn.Linear(input_dim, hidden_dim)
        self.output = nn.Linear(hidden_dim, n_classes)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.output(torch.sigmoid(self.hidden(features))))


class MLPClassifier(nn.Module):
    """Same widths as ``PaperNNClassifier``, returning logits."""

    def __init__(self, input_dim: int, hidden_dim: int, n_classes: int):
        super().__init__()
        self.hidden = nn.Linear(input_dim, hidden_dim)
        self.output = nn.Linear(hidden_dim, n_classes)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.output(torch.sigmoid(self.hidden(features)))


def count_parameters(module: nn.Module) -> int:
    """Number of trainable parameters."""
    return sum(
        parameter.numel()
        for parameter in module.parameters()
        if parameter.requires_grad
    )


__all__ = ["EmbeddingNetwork", "MLPClassifier", "PaperNNClassifier", "count_parameters"]
