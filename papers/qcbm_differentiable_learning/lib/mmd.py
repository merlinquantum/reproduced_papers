"""Mixture-of-Gaussians MMD loss (paper Eq. 1) and its parameter-shift gradient (Eq. 2).

For distributions ``p`` and ``q`` over the ``2**n`` basis states the squared MMD is
``(p - q)^T K (p - q)`` with kernel ``K(x, y) = (1/c) sum_i exp(-|x - y|^2 / (2 sigma_i))``.
The bandwidth ``sigma_i`` multiplies ``2`` as written in Eq. (1), so it acts as a variance;
the reference code uses the same convention (``gamma = 1 / (2 sigma)``).
"""

from __future__ import annotations

import numpy as np

from .data import basis_bits


class MixtureOfGaussiansMMD:
    """Squared-MMD loss with a mixture-of-Gaussians kernel on the basis states.

    Parameters
    ----------
    num_qubits : int
        Number of qubits ``n``.
    bandwidths : list of float
        Kernel bandwidths ``sigma_i``.
    metric : str
        ``hamming`` uses the squared bit distance (Bars-and-Stripes bit-string
        samples); ``integer`` uses the squared distance between the integers
        encoded by the bit strings (Gaussian mixture).
    normalization : str
        ``mean`` divides the sum by the number of bandwidths ``c`` as in Eq. (1);
        ``sum`` omits the ``1/c`` factor as the reference code does.

    Raises
    ------
    ValueError
        If ``metric`` or ``normalization`` is unknown.
    """

    def __init__(
        self, num_qubits: int, bandwidths: list[float], metric: str, normalization: str
    ) -> None:
        if normalization not in {"mean", "sum"}:
            raise ValueError(f"Unknown kernel normalization {normalization!r}")
        states = np.arange(2**num_qubits)
        if metric == "hamming":
            bits = basis_bits(num_qubits)
            squared_distance = np.zeros((len(states), len(states)), dtype=np.float64)
            for column in range(num_qubits):
                squared_distance += bits[:, None, column] != bits[None, :, column]
        elif metric == "integer":
            squared_distance = (states[:, None] - states[None, :]).astype(
                np.float64
            ) ** 2
        else:
            raise ValueError(f"Unknown kernel metric {metric!r}")
        kernel = sum(np.exp(-squared_distance / (2.0 * sigma)) for sigma in bandwidths)
        if normalization == "mean":
            kernel = kernel / len(bandwidths)
        self.kernel = np.asarray(kernel, dtype=np.float64)
        self.bandwidths = list(bandwidths)
        self.metric = metric
        self.normalization = normalization

    def loss(
        self, model_distribution: np.ndarray, target_distribution: np.ndarray
    ) -> float:
        """Squared MMD between two distributions (paper Eq. 1)."""
        difference = model_distribution - target_distribution
        return float(difference @ self.kernel @ difference)

    def kernel_times_difference(
        self, model_distribution: np.ndarray, target_distribution: np.ndarray
    ) -> np.ndarray:
        """``K (p - pi)``; the gradient of Eq. (2) is ``(p+ - p-) . K (p - pi)``."""
        return self.kernel @ (model_distribution - target_distribution)
