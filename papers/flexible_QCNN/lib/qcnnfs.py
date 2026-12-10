"""Analytic model of the QCNNFS circuits (Yu, Lin, Cai, arXiv 2412.00645 v1).

Every quantity here is the exact output distribution of the paper's circuits,
derived from Sec. III. ``lib/circuits.py`` builds the same circuits gate by
gate, and the ``circuit-correctness`` experiment checks that the two agree.

Layer outputs (M x M image, N x N kernel, conv stride s, N' x N' pool window,
pool stride s', K classes):

* Convolution (Eqs. 11-12). The good branch (register c5 = 0) has probability
  ``sin^2(theta_m') = (N^2 + r'_m') / (2 N^2)`` with
  ``r'_m' = sum_n r~_m w~_n``, ``r~ = r / ||G||_F`` and ``w~ = w / ||W||_F``.
  QAE estimates ``theta``, and Eq. (S1.8) recovers
  ``r' = 2 N^2 sin^2(theta) - N^2``.
* Average pooling (Eqs. 22-25). The good branch (p5 = p6 = 0) has probability
  ``(N'^2 + r''_m'') / (2 M'^2 N'^2)`` with ``r''`` the window *sum* of r'.
  ``r'' = 2 M'^2 N'^2 sin^2(theta') - N'^2``.
* Fully connected (Eq. 32).
  ``Prob(k, 0) = (Mbar^2 + sum r_bar w^k) / (2 K Mbar^2)``, where ``Mbar^2`` is
  the number of input features. The prediction is the argmax over k.

Amplitude encoding needs ``abs(value) <= 1``. The conv output always satisfies
this (Cauchy-Schwarz), but a QAE estimate or a window sum can exceed it. The
pooled value passed to the FC layer is therefore the window *average*
``r'' / N'^2``, and estimates are clipped to [-1, 1] before re-encoding. The
FC decision is unchanged by these positive rescalings (no bias, argmax), so
they are not counted as deviations from the paper's model.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch.nn import functional as F


def output_side(input_side: int, window: int, stride: int) -> int:
    """Return the side length of a valid (no padding) sliding-window output.

    Parameters
    ----------
    input_side : int
        Side length of the input map.
    window : int
        Window side length.
    stride : int
        Window stride.

    Returns
    -------
    int
        ``(input_side - window) // stride + 1`` (floor, as in a classical CNN).

    Raises
    ------
    ValueError
        If the window does not fit or the stride is not positive.
    """
    if stride < 1:
        raise ValueError(f"stride must be >= 1, got {stride}")
    if window > input_side:
        raise ValueError(f"window {window} larger than input side {input_side}")
    return (input_side - window) // stride + 1


@dataclass(frozen=True)
class QCNNFSGeometry:
    """Sizes of one conv + average-pool + FC QCNNFS model.

    Attributes
    ----------
    image_side : int
        M, the input image side.
    kernel_size : int
        N, the convolution window side.
    conv_stride : int
        s, the convolution stride.
    pool_size : int
        N', the pooling window side.
    pool_stride : int
        s', the pooling stride.
    num_classes : int
        K, the number of FC outputs.
    """

    image_side: int
    kernel_size: int
    conv_stride: int
    pool_size: int
    pool_stride: int
    num_classes: int

    @property
    def conv_side(self) -> int:
        """M', the feature-map side after convolution."""
        return output_side(self.image_side, self.kernel_size, self.conv_stride)

    @property
    def pool_side(self) -> int:
        """M'', the feature-map side after pooling (Mbar in the FC layer)."""
        return output_side(self.conv_side, self.pool_size, self.pool_stride)

    @property
    def num_fc_inputs(self) -> int:
        """Mbar^2, the number of features entering the FC layer."""
        return self.pool_side**2


def normalized_kernel(kernel: torch.Tensor) -> torch.Tensor:
    """Return ``w~ = w / ||W||_F`` (Sec. III B, S1.5)."""
    norm = kernel.norm()
    if norm <= 0:
        raise ValueError("The convolution kernel is all zero.")
    return kernel / norm


def fc_amplitude_weights(fc_weight: torch.Tensor) -> torch.Tensor:
    """Scale FC weights into [-1, 1] so they can be amplitude-encoded (S3.2).

    The paper only requires ``abs(w) <= 1``. Dividing by the largest magnitude is
    a positive rescaling, so the argmax decision of Eq. (32) is unchanged.
    """
    scale = fc_weight.abs().max()
    if scale <= 0:
        raise ValueError("The FC weights are all zero.")
    return fc_weight / scale


def conv_features(
    images: torch.Tensor, kernel: torch.Tensor, stride: int
) -> torch.Tensor:
    """Exact convolution features ``r'_m' = sum_n r~_m w~_n`` for unit-norm images.

    Parameters
    ----------
    images : torch.Tensor
        Shape ``(B, 1, M, M)``, each image with unit Frobenius norm.
    kernel : torch.Tensor
        Shape ``(N, N)``; normalised internally.
    stride : int
        Convolution stride s.

    Returns
    -------
    torch.Tensor
        Shape ``(B, M', M')`` with entries in [-1, 1].
    """
    weight = normalized_kernel(kernel).to(images.dtype).view(1, 1, *kernel.shape)
    return F.conv2d(images, weight, stride=stride).squeeze(1)


def window_sums(feature_map: torch.Tensor, window: int, stride: int) -> torch.Tensor:
    """Return the sliding-window sums ``r''`` of a ``(B, M', M')`` map (Eq. 25)."""
    pooled = F.avg_pool2d(feature_map.unsqueeze(1), window, stride=stride)
    return pooled.squeeze(1) * window**2


def conv_good_probability(features: torch.Tensor, kernel_size: int) -> torch.Tensor:
    """``sin^2(theta_m') = (N^2 + r') / (2 N^2)`` of Eq. (12)."""
    return (kernel_size**2 + features) / (2 * kernel_size**2)


def pool_good_probability(
    sums: torch.Tensor, pool_size: int, conv_side: int
) -> torch.Tensor:
    """``sin^2(theta'_m'') = (N'^2 + r'') / (2 M'^2 N'^2)`` of Eqs. (22)-(24)."""
    return (pool_size**2 + sums) / (2 * conv_side**2 * pool_size**2)


def fc_probabilities(features: torch.Tensor, fc_weight: torch.Tensor) -> torch.Tensor:
    """Measurement distribution over ``(k, f6)`` of Eq. (32).

    Parameters
    ----------
    features : torch.Tensor
        Shape ``(B, Mbar^2)`` with entries in [-1, 1].
    fc_weight : torch.Tensor
        Shape ``(K, Mbar^2)`` with entries in [-1, 1].

    Returns
    -------
    torch.Tensor
        Shape ``(B, K, 2)``; ``[..., k, 0]`` is ``Prob(k, 0)`` and
        ``[..., k, 1]`` is ``Prob(k, 1)``. Each row sums to 1.
    """
    num_classes, num_features = fc_weight.shape
    overlap = features @ fc_weight.T.to(features.dtype)
    norm = 2 * num_classes * num_features
    return torch.stack(
        ((num_features + overlap) / norm, (num_features - overlap) / norm), dim=-1
    )


def qae_outcome_distribution(
    good_probability: torch.Tensor, qae_bits: int
) -> torch.Tensor:
    """Exact outcome distribution of canonical QAE (Brassard et al. 2002).

    With ``a = sin^2(theta)``, the Grover operator has eigenphases
    ``+-theta / pi``. A ``t``-qubit phase estimation on ``A|0>`` returns ``y``
    with probability ``(F(y/T - theta/pi) + F(y/T + theta/pi)) / 2``, where
    ``T = 2^t`` and ``F(d) = sin^2(T pi d) / (T^2 sin^2(pi d))`` (Fejer kernel,
    equal to 1 at integer ``d``).

    Parameters
    ----------
    good_probability : torch.Tensor
        Any shape, values in [0, 1].
    qae_bits : int
        Number of evaluation qubits t (``log(1/eps)`` in the paper).

    Returns
    -------
    torch.Tensor
        Shape ``(*good_probability.shape, 2^t)``; sums to 1 on the last axis.
    """
    if qae_bits < 1:
        raise ValueError(f"qae_bits must be >= 1, got {qae_bits}")
    grid = 2**qae_bits
    phase = torch.arcsin(good_probability.clamp(0.0, 1.0).sqrt()) / math.pi
    outcomes = torch.arange(grid, dtype=good_probability.dtype) / grid
    outcomes = outcomes.view(*([1] * good_probability.dim()), grid)
    phase = phase.unsqueeze(-1)

    def fejer(offset: torch.Tensor) -> torch.Tensor:
        denominator = torch.sin(math.pi * offset)
        numerator = torch.sin(grid * math.pi * offset)
        near_integer = denominator.abs() < 1e-12
        safe = torch.where(near_integer, torch.ones_like(denominator), denominator)
        value = (numerator / (grid * safe)) ** 2
        return torch.where(near_integer, torch.ones_like(value), value)

    distribution = 0.5 * (fejer(outcomes - phase) + fejer(outcomes + phase))
    return distribution / distribution.sum(dim=-1, keepdim=True)


def qae_estimates(qae_bits: int, dtype: torch.dtype) -> torch.Tensor:
    """Amplitude estimate ``sin^2(pi y / T)`` for every QAE outcome ``y``."""
    grid = 2**qae_bits
    return torch.sin(math.pi * torch.arange(grid, dtype=dtype) / grid) ** 2


def sample_qae(
    good_probability: torch.Tensor, qae_bits: int | None, generator: torch.Generator
) -> torch.Tensor:
    """Draw one QAE amplitude estimate per entry; exact when ``qae_bits`` is None.

    Parameters
    ----------
    good_probability : torch.Tensor
        True good-branch probabilities, any shape.
    qae_bits : int | None
        Evaluation qubits t. ``None`` returns the exact probabilities (the
        ``eps -> 0`` limit, i.e. the classical counterpart).
    generator : torch.Generator
        Source of randomness for the measurement outcome.

    Returns
    -------
    torch.Tensor
        Estimates with the same shape as ``good_probability``.
    """
    if qae_bits is None:
        return good_probability
    distribution = qae_outcome_distribution(good_probability, qae_bits)
    flat = distribution.reshape(-1, distribution.shape[-1])
    outcomes = torch.multinomial(flat, 1, generator=generator).squeeze(1)
    estimates = qae_estimates(qae_bits, good_probability.dtype)[outcomes]
    return estimates.reshape(good_probability.shape)


def _argmax_random_ties(
    values: torch.Tensor, generator: torch.Generator
) -> torch.Tensor:
    """Row-wise argmax that breaks exact ties uniformly at random."""
    jitter = torch.rand(values.shape, generator=generator, dtype=torch.float64)
    is_max = values == values.max(dim=-1, keepdim=True).values
    return torch.where(is_max, jitter, torch.full_like(jitter, -1.0)).argmax(dim=-1)


@dataclass(frozen=True)
class QCNNFSOutputs:
    """Intermediate and final outputs of one QCNNFS forward pass."""

    conv_features: torch.Tensor
    pooled_features: torch.Tensor
    fc_probabilities: torch.Tensor
    predictions: torch.Tensor


def qcnnfs_forward(
    images: torch.Tensor,
    kernel: torch.Tensor,
    fc_weight: torch.Tensor,
    geometry: QCNNFSGeometry,
    qae_bits: int | None,
    shots: int | None,
    generator: torch.Generator,
) -> QCNNFSOutputs:
    """Run the layer-by-layer QCNNFS pipeline of Sec. V on a batch of images.

    Sec. V simulates the conv, pool and FC circuits separately and joins them by
    "measurement and recoding". The QAE estimate of each conv feature is
    therefore re-encoded as the pooling input, and the QAE estimate of each
    pooled feature as the FC input.

    Parameters
    ----------
    images : torch.Tensor
        Shape ``(B, 1, M, M)``, unit Frobenius norm.
    kernel : torch.Tensor
        Shape ``(N, N)`` convolution kernel (any scale).
    fc_weight : torch.Tensor
        Shape ``(K, Mbar^2)`` FC weights (any scale).
    geometry : QCNNFSGeometry
        Layer sizes and strides.
    qae_bits : int | None
        QAE evaluation qubits for conv and pooling. ``None`` gives exact
        amplitudes.
    shots : int | None
        FC readout shots. ``None`` takes the argmax of the exact Eq. (32).
    generator : torch.Generator
        Randomness for QAE outcomes, readout shots and tie-breaking.

    Returns
    -------
    QCNNFSOutputs
        Re-encoded conv features ``(B, M', M')``, pooled FC inputs
        ``(B, Mbar^2)``, exact FC distributions ``(B, K, 2)`` given those
        inputs, and predicted class indices ``(B,)``.
    """
    n = geometry.kernel_size
    pool = geometry.pool_size
    conv_side = geometry.conv_side

    exact_conv = conv_features(images, kernel, geometry.conv_stride)
    conv_amplitude = sample_qae(
        conv_good_probability(exact_conv, n), qae_bits, generator
    )
    conv_estimate = (2 * n**2 * conv_amplitude - n**2).clamp(-1.0, 1.0)

    exact_sums = window_sums(conv_estimate, pool, geometry.pool_stride)
    pool_amplitude = sample_qae(
        pool_good_probability(exact_sums, pool, conv_side), qae_bits, generator
    )
    sum_estimate = 2 * conv_side**2 * pool**2 * pool_amplitude - pool**2
    pooled = (sum_estimate / pool**2).clamp(-1.0, 1.0).flatten(1)

    weights = fc_amplitude_weights(fc_weight).to(images.dtype)
    probabilities = fc_probabilities(pooled, weights)
    good_branch = probabilities[..., 0]
    if shots is None:
        predictions = _argmax_random_ties(good_branch, generator)
    else:
        flat = probabilities.reshape(probabilities.shape[0], -1)
        counts = torch.stack(
            [
                torch.bincount(
                    torch.multinomial(
                        row, shots, replacement=True, generator=generator
                    ),
                    minlength=flat.shape[1],
                )
                for row in flat
            ]
        ).reshape(probabilities.shape)
        predictions = _argmax_random_ties(counts[..., 0].to(torch.float64), generator)
    return QCNNFSOutputs(conv_estimate, pooled, probabilities, predictions)
