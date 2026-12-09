"""Classical random-projection control for the MOLGAN-QRL reward network.

Phase 5 fair-comparison baseline (pre-declared in the Phase 1 Fair Baseline
Plan): the same truncated 9-value node-feature input, passed through a FROZEN
random projection with a bounded nonlinearity, followed by the same trained
``Linear(9, 1)`` readout as the quantum reward modules. Parameter-matched to
the released VQC:

- VQC (frozen, as released): 81 weights (3 layers x 9 wires x 3 angles),
  outputs 9 PauliZ expectation values in [-1, 1], then Linear(9, 1).
- This control: a frozen 9x9 random matrix (81 weights, angle-scaled), the
  cos() nonlinearity (outputs in [-1, 1], the classical shadow of an
  angle-encoding circuit), then the same Linear(9, 1).

The projection matrix is drawn from torch's RNG, so the runner's
``torch.manual_seed(seed)`` makes it seed-dependent and reproducible, exactly
like the VQC weights and the MerLin mesh parameters. It is registered as a
buffer: moved with the module, saved in the state dict, never a parameter,
and never trained — mirroring the released code's detached-VQC semantics.
"""

from __future__ import annotations

import math

import torch
from torch import nn

N_FEATURES = 9


class RandomProjectionReward(nn.Module):
    """Frozen random projection + cos nonlinearity + trained Linear(9, 1).

    Parameters
    ----------
    n_features : int
        Input feature count and projection width (9, as the native VQC).
    scale : float
        Scaling applied to the random projection matrix entries; pi keeps
        the phase range comparable to the native angle embedding.
    """

    def __init__(self, n_features=N_FEATURES, scale=math.pi):
        super().__init__()
        self.n_features = n_features
        self.scale = scale
        weights = (torch.randn(n_features, n_features) * scale).requires_grad_(False)
        self.register_buffer("projection", weights)
        self.linear = nn.Linear(n_features, 1)

    def forward(self, x):
        feats = torch.flatten(x, start_dim=1)[:, : self.n_features]
        feats = feats.to(self.projection.device, torch.float32)
        projected = torch.cos(feats @ self.projection.T)
        return self.linear(projected)
