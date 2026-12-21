"""MMD training objective of a QCBM: loss, Eq. (2) parameter-shift gradient, sampling noise.

Measurement-noise model (paper Sec. III A). With a measurement batch size ``N`` every
output distribution that enters the loss or gradient is replaced by the histogram of
``N`` independent samples; ``N = None`` means exact probabilities (``N = infinity``).
The sampled loss is therefore the plug-in V-statistic ``(p_hat - pi)^T K (p_hat - pi)``
as in the reference code. In the sampled gradient ``(p_hat+ - p_hat-) . K (p_hat - pi)``
the shifted and unshifted distributions are estimated from independent samples, so
each product is an unbiased estimate of the corresponding term of Eq. (2).

Measurement accounting (paper footnote 66): one parameter-shift gradient costs
``(2 P + 1) N`` measurements; one CMA-ES generation costs ``population * N``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .mmd import MixtureOfGaussiansMMD
from .qcbm import QcbmCircuit


@dataclass
class Evaluation:
    """Result of one loss-and-gradient evaluation."""

    gradient: np.ndarray
    loss_exact: float
    loss_sampled: float | None
    measurements: int


class QcbmObjective:
    """Loss and gradients of the MMD objective for one circuit and one training distribution.

    Parameters
    ----------
    circuit : QcbmCircuit
        The parametrized circuit.
    mmd : MixtureOfGaussiansMMD
        The MMD loss.
    training_distribution : numpy.ndarray
        Distribution entering the loss (exact BAS distribution, or the histogram of
        the Gaussian-mixture training samples).
    measurement_batch_size : int or None
        Measurements ``N`` per estimated distribution. ``None`` or ``0`` means exact.
    rng : numpy.random.Generator
        Generator for measurement sampling.
    """

    def __init__(
        self,
        circuit: QcbmCircuit,
        mmd: MixtureOfGaussiansMMD,
        training_distribution: np.ndarray,
        measurement_batch_size: int | None,
        rng: np.random.Generator,
    ) -> None:
        self.circuit = circuit
        self.mmd = mmd
        self.training_distribution = training_distribution
        self.measurement_batch_size = measurement_batch_size or None
        self.rng = rng
        self._kernel_torch = torch.as_tensor(
            mmd.kernel, dtype=circuit.dtype, device=circuit.device
        )
        self._target_torch = torch.as_tensor(
            training_distribution, dtype=circuit.dtype, device=circuit.device
        )

    @property
    def num_parameters(self) -> int:
        return self.circuit.num_parameters

    def probabilities(self, thetas: np.ndarray) -> np.ndarray:
        """Exact output distributions for parameter vectors of shape ``(B, P)``."""
        with torch.no_grad():
            probabilities = self.circuit.probabilities(
                torch.as_tensor(np.atleast_2d(thetas))
            )
        return probabilities.cpu().numpy().astype(np.float64)

    def sample_histograms(
        self, probabilities: np.ndarray, num_measurements: int
    ) -> np.ndarray:
        """Histograms of ``N`` projective measurements per distribution (rows)."""
        probabilities = probabilities / probabilities.sum(axis=1, keepdims=True)
        counts = np.stack(
            [self.rng.multinomial(num_measurements, row) for row in probabilities]
        )
        return counts / num_measurements

    def exact_loss(self, theta: np.ndarray) -> float:
        """Exact MMD loss at ``theta`` (``N = infinity``)."""
        return self.mmd.loss(self.probabilities(theta)[0], self.training_distribution)

    def sampled_losses(self, thetas: np.ndarray) -> tuple[np.ndarray, int]:
        """Loss of each parameter vector under the measurement-noise model.

        Returns the losses and the number of measurements spent (``B * N``; 0 when exact).
        """
        probabilities = self.probabilities(thetas)
        if self.measurement_batch_size is None:
            return np.array(
                [
                    self.mmd.loss(row, self.training_distribution)
                    for row in probabilities
                ]
            ), 0
        histograms = self.sample_histograms(probabilities, self.measurement_batch_size)
        losses = np.array(
            [self.mmd.loss(row, self.training_distribution) for row in histograms]
        )
        return losses, len(histograms) * self.measurement_batch_size

    def autograd_evaluation(self, theta: np.ndarray) -> Evaluation:
        """Exact loss and exact gradient by backpropagation through the simulation.

        Mathematically identical to the parameter-shift gradient with exact
        probabilities (verified in E1); used for ``N = infinity`` runs.
        """
        theta_tensor = (
            torch.as_tensor(theta, dtype=self.circuit.dtype, device=self.circuit.device)
            .reshape(1, -1)
            .clone()
        )
        theta_tensor.requires_grad_(True)
        probabilities = self.circuit.probabilities(theta_tensor)[0]
        difference = probabilities - self._target_torch
        loss = difference @ self._kernel_torch @ difference
        (gradient,) = torch.autograd.grad(loss, theta_tensor)
        loss_value = float(loss.detach())
        return Evaluation(
            gradient.reshape(-1).cpu().numpy().astype(np.float64), loss_value, None, 0
        )

    def shifted_parameters(self, theta: np.ndarray) -> np.ndarray:
        """Batch ``[theta, theta + pi/2 e_i (all i), theta - pi/2 e_i (all i)]`` of size ``2P + 1``."""
        size = len(theta)
        shift = (np.pi / 2.0) * np.eye(size)
        return np.concatenate(
            [theta[None, :], theta[None, :] + shift, theta[None, :] - shift]
        )

    def parameter_shift_evaluation(
        self, theta: np.ndarray, measurement_batch_size: int | None = None
    ) -> Evaluation:
        """Paper Eq. (2) gradient from output distributions at shifted parameters.

        ``dL/dtheta_i = (p+_i - p-_i) . K (p - pi)`` with ``p+-_i = p_{theta +- pi/2 e_i}``.

        Parameters
        ----------
        theta : numpy.ndarray
            Parameter vector.
        measurement_batch_size : int or None
            Overrides the objective's ``N``. Default value is None (use the objective's own).
        """
        size = len(theta)
        batch_size = (
            self.measurement_batch_size
            if measurement_batch_size is None
            else (measurement_batch_size or None)
        )
        exact_probabilities = self.probabilities(self.shifted_parameters(theta))
        loss_exact = self.mmd.loss(exact_probabilities[0], self.training_distribution)
        if batch_size is None:
            distributions, loss_sampled, measurements = exact_probabilities, None, 0
        else:
            distributions = self.sample_histograms(exact_probabilities, batch_size)
            loss_sampled = self.mmd.loss(distributions[0], self.training_distribution)
            measurements = (2 * size + 1) * batch_size
        direction = self.mmd.kernel_times_difference(
            distributions[0], self.training_distribution
        )
        gradient = (distributions[1 : size + 1] - distributions[size + 1 :]) @ direction
        return Evaluation(gradient, loss_exact, loss_sampled, measurements)

    def sampled_jacobian_evaluation(self, theta: np.ndarray) -> Evaluation:
        """Gradient ``2 J^T K (p_hat - pi)`` with a sampled histogram and the exact Jacobian ``J = dp/dtheta``.

        Used for photonic circuits, where the pi/2 parameter-shift rule of Eq. (2) does not
        apply. ``K (p_hat - pi)`` is linear in the histogram, so the estimate is unbiased
        for the exact gradient; the shot noise of the shifted distributions in Eq. (2) is
        absent, so it is less noisy than the paper's estimator. Simulator-only: the exact
        Jacobian is not a hardware measurement. Only ``N`` measurements per step are counted.
        """
        theta_tensor = (
            torch.as_tensor(theta, dtype=self.circuit.dtype, device=self.circuit.device)
            .reshape(1, -1)
            .clone()
        )
        theta_tensor.requires_grad_(True)
        probabilities = self.circuit.probabilities(theta_tensor)[0]
        exact_probabilities = probabilities.detach().cpu().numpy().astype(np.float64)
        if self.measurement_batch_size is None:
            histogram, loss_sampled, measurements = exact_probabilities, None, 0
        else:
            histogram = self.sample_histograms(
                exact_probabilities[None, :], self.measurement_batch_size
            )[0]
            loss_sampled = self.mmd.loss(histogram, self.training_distribution)
            measurements = self.measurement_batch_size
        direction = torch.as_tensor(
            self.mmd.kernel_times_difference(histogram, self.training_distribution),
            dtype=self.circuit.dtype,
            device=self.circuit.device,
        )
        (gradient,) = torch.autograd.grad(2.0 * probabilities @ direction, theta_tensor)
        loss_exact = self.mmd.loss(exact_probabilities, self.training_distribution)
        return Evaluation(
            gradient.reshape(-1).cpu().numpy().astype(np.float64),
            loss_exact,
            loss_sampled,
            measurements,
        )

    def evaluate(self, theta: np.ndarray) -> Evaluation:
        """Loss and gradient used for training.

        Autograd when exact; for finite ``N`` the Eq. (2) parameter shift on qubit circuits
        and the sampled-histogram times exact-Jacobian estimator on photonic circuits.
        """
        if self.measurement_batch_size is None:
            return self.autograd_evaluation(theta)
        if getattr(self.circuit, "gradient_estimator", None) == "autograd_jacobian":
            return self.sampled_jacobian_evaluation(theta)
        return self.parameter_shift_evaluation(theta)

    def finite_difference_gradient(self, theta: np.ndarray, delta: float) -> np.ndarray:
        """Central finite difference of the exact loss (for validation only)."""
        gradient = np.zeros(len(theta))
        for index in range(len(theta)):
            plus, minus = theta.copy(), theta.copy()
            plus[index] += delta / 2.0
            minus[index] -= delta / 2.0
            gradient[index] = (self.exact_loss(plus) - self.exact_loss(minus)) / delta
        return gradient
