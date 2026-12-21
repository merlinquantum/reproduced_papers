"""Classical baselines scored with the same kernel and metrics as the QCBM (Phase 1 plan E9).

* ``uniform``: uniform distribution over all ``2**n`` bit strings (floor).
* ``independent_marginal``: product of the training bit marginals; shows how much
  correlation structure the QCBM learns beyond per-bit statistics.
* ``rbm``: restricted Boltzmann machine trained by exact maximum likelihood with the
  partition function enumerated over all ``2**n`` visible states. With 27 hidden units it
  has ``n * 27 + n + 27`` parameters: 279 for ``n = 9`` (equal to the depth-10 QCBM) and
  307 for ``n = 10`` (QCBM: 310).
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import torch

from .data import basis_bits


def uniform_distribution(num_qubits: int) -> np.ndarray:
    return np.full(2**num_qubits, 1.0 / 2**num_qubits)


def independent_marginal_distribution(
    training_distribution: np.ndarray, num_qubits: int
) -> np.ndarray:
    """Product distribution with the bit marginals of the training distribution."""
    bits = basis_bits(num_qubits).astype(np.float64)
    marginal_one = bits.T @ training_distribution
    log_probability = bits @ np.log(np.maximum(marginal_one, 1e-300)) + (
        1 - bits
    ) @ np.log(np.maximum(1 - marginal_one, 1e-300))
    probability = np.exp(log_probability)
    return probability / probability.sum()


class ExactRBM:
    """Binary RBM with exact likelihood over all visible states (small ``n`` only).

    Parameters
    ----------
    num_visible : int
        Number of visible units ``n``.
    num_hidden : int
        Number of hidden units.
    init_std : float
        Standard deviation of the Gaussian weight initialization.
    generator : torch.Generator
        Seeded generator for the initialization.
    """

    def __init__(
        self,
        num_visible: int,
        num_hidden: int,
        init_std: float,
        generator: torch.Generator,
    ) -> None:
        self.weights = (
            init_std
            * torch.randn(
                num_visible, num_hidden, generator=generator, dtype=torch.float64
            )
        ).requires_grad_(True)
        self.visible_bias = torch.zeros(
            num_visible, dtype=torch.float64, requires_grad=True
        )
        self.hidden_bias = torch.zeros(
            num_hidden, dtype=torch.float64, requires_grad=True
        )
        self.states = torch.as_tensor(basis_bits(num_visible), dtype=torch.float64)

    @property
    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def parameters(self) -> list[torch.Tensor]:
        return [self.weights, self.visible_bias, self.hidden_bias]

    def negative_log_free_energy(self) -> torch.Tensor:
        """``-F(v) = b.v + sum_j log(1 + exp(c_j + (W^T v)_j))`` for every visible state."""
        return self.states @ self.visible_bias + torch.nn.functional.softplus(
            self.hidden_bias + self.states @ self.weights
        ).sum(dim=1)

    def distribution(self) -> torch.Tensor:
        return torch.softmax(self.negative_log_free_energy(), dim=0)

    def loss(self, training_distribution: torch.Tensor) -> torch.Tensor:
        """Exact negative log-likelihood of the training distribution (up to its entropy)."""
        return -(
            training_distribution
            * torch.log_softmax(self.negative_log_free_energy(), dim=0)
        ).sum()


def train_rbm(
    training_distribution: np.ndarray,
    num_qubits: int,
    baseline_cfg: dict,
    seed: int,
    on_step: Callable[[int, dict], None],
) -> np.ndarray:
    """Train an exact-likelihood RBM with Adam and return its distribution."""
    generator = torch.Generator().manual_seed(seed)
    rbm = ExactRBM(
        num_qubits, baseline_cfg["hidden_units"], baseline_cfg["init_std"], generator
    )
    target = torch.as_tensor(training_distribution, dtype=torch.float64)
    optimizer = torch.optim.Adam(
        rbm.parameters(),
        lr=baseline_cfg["learning_rate"],
        betas=(baseline_cfg["beta1"], 0.999),
    )
    for step in range(1, baseline_cfg["steps"] + 1):
        optimizer.zero_grad()
        loss = rbm.loss(target)
        loss.backward()
        optimizer.step()
        on_step(step, {"negative_log_likelihood": float(loss.detach())})
    with torch.no_grad():
        return rbm.distribution().numpy()
