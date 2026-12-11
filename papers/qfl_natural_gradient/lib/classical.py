"""Parameter-matched classical control for the FQNGD comparison (Phase 5).

A one-hidden-layer tanh MLP on the same 8 PCA features, with a flat parameter
vector so it plugs into the unchanged federated loop in ``lib/federated.py``
(same clients, aggregation, optimizers and number of updates as the VQC runs).
It is a control for the "is the circuit itself competitive" question; it is not
part of the paper's method. FQNGD is not defined for it: the metric tensor of
FQNGD is the quantum geometric tensor of a circuit.
"""

from __future__ import annotations

import math

import torch


class ClassicalMLP:
    """MLP ``num_features -> hidden_units -> num_classes`` with tanh activation.

    Parameters
    ----------
    num_features : int
        Input width (8 PCA components).
    hidden_units : int
        Hidden width. The parameter count is
        ``hidden_units * (num_features + 1) + num_classes * (hidden_units + 1)``.
    num_classes : int
        Number of output logits.
    readout_scale : float
        Multiplier applied to the output logits (1.0 leaves them unscaled).
    dtype : torch.dtype
        Real dtype of parameters and activations.
    device : str
        Torch device.
    """

    # The federated loop reports hardware circuit counts only for circuit models.
    is_circuit_model = False

    def __init__(
        self,
        num_features: int,
        hidden_units: int,
        num_classes: int,
        readout_scale: float,
        dtype: torch.dtype,
        device: str,
    ) -> None:
        if hidden_units < 1:
            raise ValueError("hidden_units must be at least 1")
        self.num_features = num_features
        self.hidden_units = hidden_units
        self.num_classes = num_classes
        self.readout_scale = readout_scale
        self.real_dtype = dtype
        self.device = torch.device(device)

    @property
    def num_parameters(self) -> int:
        """Total number of trainable parameters."""
        return self.hidden_units * (self.num_features + 1) + self.num_classes * (
            self.hidden_units + 1
        )

    def _unpack(self, theta: torch.Tensor):
        # Layout: W1 (hidden x features), b1, W2 (classes x hidden), b2.
        h, f, c = self.hidden_units, self.num_features, self.num_classes
        w1 = theta[: h * f].reshape(h, f)
        b1 = theta[h * f : h * f + h]
        offset = h * f + h
        w2 = theta[offset : offset + c * h].reshape(c, h)
        b2 = theta[offset + c * h :]
        return w1, b1, w2, b2

    def initial_parameters(
        self, init: str, init_scale: float, generator: torch.Generator
    ) -> torch.Tensor:
        """Glorot-uniform weights times ``init_scale`` and zero biases.

        Raises
        ------
        ValueError
            If ``init`` is not ``"glorot"``.
        """
        if init != "glorot":
            raise ValueError(f"classical model.init must be 'glorot', got '{init}'")
        h, f, c = self.hidden_units, self.num_features, self.num_classes
        bound1 = init_scale * math.sqrt(6.0 / (f + h))
        bound2 = init_scale * math.sqrt(6.0 / (h + c))
        w1 = (torch.rand(h * f, generator=generator) * 2 - 1) * bound1
        w2 = (torch.rand(c * h, generator=generator) * 2 - 1) * bound2
        theta = torch.cat([w1, torch.zeros(h), w2, torch.zeros(c)])
        return theta.to(device=self.device, dtype=self.real_dtype)

    def forward(self, theta: torch.Tensor, features: torch.Tensor, **_unused):
        """Return ``(logits, None)``; the second slot mirrors the circuit models."""
        w1, b1, w2, b2 = self._unpack(theta)
        x = features.to(device=self.device, dtype=self.real_dtype)
        hidden = torch.tanh(x @ w1.T + b1)
        return self.readout_scale * (hidden @ w2.T + b2), None
