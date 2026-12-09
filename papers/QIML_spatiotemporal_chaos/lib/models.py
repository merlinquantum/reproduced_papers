"""MLP Koopman autoencoder for 1D KS (independent re-implementation of the released design).

Matches the authors' ``KoopmanAE`` in ``lib/vae_base.py`` (LOG.md D10):

* encoder: Linear layers ``[in, hidden, hidden, latent]`` with the nonlinearity
  after every layer except the last;
* latent dynamics ``K``: bias-free ``Linear(latent, latent)`` initialised as the
  orthogonal factor ``U Vᵀ`` of a Gaussian matrix with std ``1/latent``, times
  ``init_scale``;
* backward dynamics: ``pinv(Kᵀ)`` at initialisation. It is unused by the KS
  loss but kept so that the parameter count matches the released model;
* decoder: Linear layers ``[latent, hidden, hidden, in]``, nonlinearity between.

With ``in=512, hidden=5120, latent=2048`` this has 87,054,848 parameters.
The paper's unitarity penalty ``‖KᵀK − I‖²_F`` is not in the released loss
(LOG.md D7). It is available here as ``unitary_penalty()`` and is used only when
``loss.lambda_unitary > 0``.
"""

from __future__ import annotations

import torch
from torch import nn


def _mlp(widths: list[int], nonlinearity: type[nn.Module]) -> nn.Sequential:
    layers: list[nn.Module] = []
    for index in range(len(widths) - 1):
        layers.append(nn.Linear(widths[index], widths[index + 1]))
        if index < len(widths) - 2:
            layers.append(nonlinearity())
    return nn.Sequential(*layers)


class KoopmanAE1D(nn.Module):
    """One-step Koopman autoencoder ``û_{t+1} = ψ(K φ(u_t))``.

    Parameters
    ----------
    n_space : int
        Spatial grid size of the state vector.
    hidden : int
        Width of the two hidden layers in encoder and decoder.
    latent : int
        Latent (observable) dimension.
    generator : torch.Generator
        Seeded generator for the Koopman-operator initialisation.
    init_scale : float, optional
        Scale of the orthogonal initialisation. Default value is 1.0.
    """

    def __init__(
        self,
        n_space: int,
        hidden: int,
        latent: int,
        generator: torch.Generator,
        init_scale: float = 1.0,
    ):
        super().__init__()
        self.encoder = _mlp([n_space, hidden, hidden, latent], nn.ReLU)
        self.decoder = _mlp([latent, hidden, hidden, n_space], nn.ReLU)
        self.koopman = nn.Linear(latent, latent, bias=False)
        self.koopman_back = nn.Linear(latent, latent, bias=False)
        with torch.no_grad():
            gaussian = torch.randn(latent, latent, generator=generator) * (1.0 / latent)
            u, _, v = torch.linalg.svd(gaussian)
            self.koopman.weight.copy_((u @ v) * init_scale)
            self.koopman_back.weight.copy_(torch.linalg.pinv(self.koopman.weight.t()))

    def forward(self, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the one-step prediction and the autoencoder reconstruction.

        Parameters
        ----------
        state : torch.Tensor
            Shape ``(batch, n_space)``.

        Returns
        -------
        tuple of torch.Tensor
            ``(prediction, reconstruction)``, each ``(batch, n_space)``.
        """
        latent = self.encoder(state)
        return self.decoder(self.koopman(latent)), self.decoder(latent)

    def unitary_penalty(self) -> torch.Tensor:
        """``‖KᵀK − I‖²_F`` (paper Eq. for L_unitary)."""
        weight = self.koopman.weight
        identity = torch.eye(weight.shape[0], device=weight.device, dtype=weight.dtype)
        return torch.sum((weight.t() @ weight - identity) ** 2)


def count_trainable_parameters(model: nn.Module) -> int:
    """Number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
