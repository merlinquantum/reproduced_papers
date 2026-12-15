"""Regression kernels and kernel ridge regression (paper Eq. 2, SE17-SE19).

Every raw kernel ``k~`` is normalized as ``k(x, x') = k~(x, x') / sqrt(k~(x, x) k~(x', x'))``
(SI 5.1.1).
"""

from __future__ import annotations

import numpy as np

DIRICHLET_MAX_FREQUENCY = 3


def _normalize(cross: np.ndarray, diag_a: np.ndarray, diag_b: np.ndarray) -> np.ndarray:
    return cross / np.sqrt(np.outer(diag_a, diag_b))


def _dirichlet_factors(diff: np.ndarray) -> np.ndarray:
    """``D(d) = sum_{k=-3..3} cos(pi k d)`` for every coordinate difference."""
    frequencies = np.arange(-DIRICHLET_MAX_FREQUENCY, DIRICHLET_MAX_FREQUENCY + 1)
    return np.cos(np.pi * diff[..., None] * frequencies).sum(axis=-1)


def dirichlet_raw(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Modified Dirichlet kernel SE19a.

    ``sum_{i != j} sum_{k_i, k_j = -3..3} cos(pi (k_i d_i + k_j d_j))`` factorizes
    into ``(sum_i D_i)^2 - sum_i D_i^2`` with ``D_i = D(x_i - x'_i)``: the sine
    cross terms cancel because each frequency sum is symmetric.
    """
    factors = _dirichlet_factors(a[:, None, :] - b[None, :, :])
    return factors.sum(axis=-1) ** 2 - (factors**2).sum(axis=-1)


def gaussian_bandwidth(train_inputs: np.ndarray) -> float:
    """``alpha = N^2 / sum_ij ||x_i - x_j||^2`` over the training inputs (SE19b)."""
    sq = ((train_inputs[:, None, :] - train_inputs[None, :, :]) ** 2).sum(axis=-1)
    return float(train_inputs.shape[0] ** 2 / sq.sum())


def gaussian_raw(a: np.ndarray, b: np.ndarray, alpha: float) -> np.ndarray:
    sq = ((a[:, None, :] - b[None, :, :]) ** 2).sum(axis=-1)
    return np.exp(-alpha * sq)


def ntk_raw(
    a: np.ndarray, b: np.ndarray, depth: int, w_std: float, b_std: float
) -> np.ndarray:
    """Infinite-width NTK of a fully connected ReLU network (SE19c).

    Architecture ``Dense -> (ReLU -> Dense) x depth`` in NTK parameterization,
    the closed form computed by ``neural_tangents.stax`` for
    ``serial(Dense(W_std, b_std), Relu(), ..., Dense(W_std, b_std))``. The
    paper does not state the architecture; ``depth``, ``w_std`` and ``b_std``
    are chosen on validation (LOG.md Fair Baseline Plan).
    """
    n_features = a.shape[1]
    w2, b2 = w_std**2, b_std**2
    nngp = w2 * (a @ b.T) / n_features + b2
    var_a = w2 * (a * a).sum(axis=1) / n_features + b2
    var_b = w2 * (b * b).sum(axis=1) / n_features + b2
    ntk = nngp.copy()
    for _ in range(depth):
        norm = np.sqrt(np.outer(var_a, var_b))
        cos_angle = np.clip(nngp / norm, -1.0, 1.0)
        angle = np.arccos(cos_angle)
        relu_cov = norm * (np.sin(angle) + (np.pi - angle) * cos_angle) / (2 * np.pi)
        relu_derivative = (np.pi - angle) / (2 * np.pi)
        nngp = w2 * relu_cov + b2
        ntk = ntk * w2 * relu_derivative + nngp
        # Diagonal update: angle 0 gives relu_cov = var / 2.
        var_a = w2 * var_a / 2 + b2
        var_b = w2 * var_b / 2 + b2
    return ntk


class RegressionKernel:
    """A normalized regression kernel fitted to its training inputs."""

    def __init__(self, name: str, params: dict | None = None):
        self.name = name
        self.params = dict(params or {})
        self.alpha: float | None = None

    def fit(self, train_inputs: np.ndarray) -> RegressionKernel:
        if self.name == "gaussian":
            self.alpha = gaussian_bandwidth(train_inputs)
        return self

    def _raw(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        if self.name == "dirichlet":
            return dirichlet_raw(a, b)
        if self.name == "gaussian":
            if self.alpha is None:
                raise RuntimeError("gaussian kernel used before fit()")
            return gaussian_raw(a, b, self.alpha)
        if self.name == "ntk":
            return ntk_raw(a, b, **self.params)
        raise ValueError(f"unknown regression kernel: {self.name}")

    def _diag(self, a: np.ndarray) -> np.ndarray:
        if self.name == "gaussian":
            return np.ones(a.shape[0])
        return np.array([self._raw(row[None], row[None])[0, 0] for row in a])

    def __call__(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return _normalize(self._raw(a, b), self._diag(a), self._diag(b))


class KernelRidge:
    """Closed-form KRR (Eq. 2): ``f(x) = k(x, X) (K + lambda I)^-1 Y``, multi-output."""

    def __init__(self, kernel: RegressionKernel, ridge: float):
        self.kernel = kernel
        self.ridge = ridge

    def fit(self, inputs: np.ndarray, targets: np.ndarray) -> KernelRidge:
        self.kernel.fit(inputs)
        self.train_inputs = inputs
        gram = self.kernel(inputs, inputs)
        flat = targets.reshape(targets.shape[0], -1)
        self.coefficients = np.linalg.solve(gram + self.ridge * np.eye(len(gram)), flat)
        self.target_shape = targets.shape[1:]
        return self

    def predict(self, inputs: np.ndarray, batch: int = 2000) -> np.ndarray:
        outputs = []
        for start in range(0, len(inputs), batch):
            cross = self.kernel(inputs[start : start + batch], self.train_inputs)
            outputs.append(cross @ self.coefficients)
        return np.concatenate(outputs).reshape((len(inputs), *self.target_shape))
