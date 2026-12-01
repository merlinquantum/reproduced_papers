"""Simultaneous perturbation stochastic approximation (SPSA), paper Methods.

Matches the authors' ``function/SPSA.py`` and the inline SPSA of
``unitary_learning/train_hardware_n=*.py``: at iteration ``k = 1, 2, ...``

    c_k = c / k**gamma,    a_k = a / (A + k)**alpha,
    g_k = (f(x + c_k Delta) - f(x - c_k Delta)) / (2 c_k Delta),
    x  <- x - a_k g_k,

with ``Delta`` drawn from the Rademacher distribution. Defaults gamma = 0.101,
alpha = 0.602, A = 0 are the authors' values.
"""

from __future__ import annotations

from collections.abc import Callable

import torch


class SPSA:
    """SPSA over a list of parameter tensors, updated in place.

    Parameters
    ----------
    params : list of torch.Tensor
        Parameters to optimize. Updated in place under ``torch.no_grad``.
    a : float
        Learning-rate numerator (paper: 3 for unitary learning, 150 for metric
        learning).
    c : float
        Perturbation numerator (paper: 0.4).
    generator : torch.Generator
        Source of the Rademacher perturbations.
    alpha : float
        Learning-rate decay exponent. Default value is 0.602.
    gamma : float
        Perturbation decay exponent. Default value is 0.101.
    stability : float
        Stability constant ``A``. Default value is 0.
    """

    def __init__(
        self,
        params: list[torch.Tensor],
        a: float,
        c: float,
        generator: torch.Generator,
        alpha: float = 0.602,
        gamma: float = 0.101,
        stability: float = 0.0,
    ) -> None:
        self.params = params
        self.a = a
        self.c = c
        self.alpha = alpha
        self.gamma = gamma
        self.stability = stability
        self.generator = generator
        self.iteration = 0

    def gains(self) -> tuple[float, float]:
        """Return ``(a_k, c_k)`` for the next iteration."""
        k = self.iteration + 1
        return self.a / (self.stability + k) ** self.alpha, self.c / k**self.gamma

    def step(self, objective: Callable[[], torch.Tensor]) -> tuple[float, float]:
        """Perform one SPSA update.

        Parameters
        ----------
        objective : callable
            Evaluates the loss at the current values of ``params``.

        Returns
        -------
        tuple of float
            Loss at the positive and negative perturbations.
        """
        a_k, c_k = self.gains()
        perturbations = [
            torch.randint(0, 2, p.shape, generator=self.generator).to(p.dtype) * 2 - 1
            for p in self.params
        ]
        with torch.no_grad():
            for p, delta in zip(self.params, perturbations):
                p.add_(c_k * delta)
            loss_plus = float(objective())
            for p, delta in zip(self.params, perturbations):
                p.sub_(2 * c_k * delta)
            loss_minus = float(objective())
            for p, delta in zip(self.params, perturbations):
                p.add_(c_k * delta)
            scale = (loss_plus - loss_minus) / (2 * c_k)
            for p, delta in zip(self.params, perturbations):
                p.sub_(a_k * scale / delta)
        self.iteration += 1
        return loss_plus, loss_minus
