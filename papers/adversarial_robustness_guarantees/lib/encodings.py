"""Data encodings of Eqs. 2-4 and the trace-norm distances of Eqs. 8-10.

Angle and dense encodings are product states, so they are returned per qubit
with shape ``(..., n, 2)``; :func:`lib.statevector.product_state` builds the
full vector when needed. Amplitude encoding returns the full normalised vector.
"""

from __future__ import annotations

import torch


def angle_encoding(features: torch.Tensor) -> torch.Tensor:
    """Eq. 3: ``exp(-i x_j sigma_y)|0> = cos x_j |0> + sin x_j |1>`` per qubit.

    Parameters
    ----------
    features : torch.Tensor
        Real tensor ``(..., N)``; one qubit per feature.

    Returns
    -------
    torch.Tensor
        Complex tensor ``(..., N, 2)``.
    """
    return torch.stack([torch.cos(features), torch.sin(features)], -1).to(
        torch.complex128
    )


def dense_encoding(features: torch.Tensor) -> torch.Tensor:
    """Eq. 4: ``exp(-i x_{2j} sigma_z) exp(-i x_{2j-1} sigma_y)|0>`` per qubit.

    Parameters
    ----------
    features : torch.Tensor
        Real tensor ``(..., N)`` with even ``N``; qubit ``j`` uses features
        ``2j`` (the ``sigma_y`` angle) and ``2j + 1`` (the ``sigma_z`` angle) in
        zero-based indexing.

    Returns
    -------
    torch.Tensor
        Complex tensor ``(..., N / 2, 2)``.

    Raises
    ------
    ValueError
        If ``N`` is odd.
    """
    if features.shape[-1] % 2:
        raise ValueError("Dense encoding needs an even number of features")
    y_angles = features[..., 0::2]
    z_angles = features[..., 1::2]
    phase = torch.polar(torch.ones_like(z_angles), -z_angles)
    return torch.stack(
        [phase * torch.cos(y_angles), phase.conj() * torch.sin(y_angles)], -1
    )


def amplitude_encoding(features: torch.Tensor) -> torch.Tensor:
    """Eq. 2: ``x / ||x||_2`` as a state vector (zero-padded to a power of two).

    Parameters
    ----------
    features : torch.Tensor
        Real tensor ``(..., N)``.

    Returns
    -------
    torch.Tensor
        Complex tensor ``(..., 2**ceil(log2 N))``.
    """
    length = features.shape[-1]
    padded_length = 1 << (length - 1).bit_length()
    padded = torch.nn.functional.pad(features, (0, padded_length - length))
    return (padded / torch.linalg.vector_norm(padded, dim=-1, keepdim=True)).to(
        torch.complex128
    )


def product_overlap(first: torch.Tensor, second: torch.Tensor) -> torch.Tensor:
    """``<first|second>`` for product states given per qubit as ``(..., n, 2)``."""
    return (first.conj() * second).sum(-1).prod(-1)


def pure_trace_norm_distance(overlap: torch.Tensor) -> torch.Tensor:
    """``|| |a><a| - |b><b| ||_1 = 2 sqrt(1 - |<a|b>|^2)`` for pure states (Eq. 33).

    This is the full Schatten-1 norm used in Thm. 1 (twice the trace distance).
    """
    return 2 * torch.sqrt((1 - overlap.abs() ** 2).clamp_min(0.0))


def encoded_distance(
    encoding: str, features: torch.Tensor, perturbed: torch.Tensor
) -> torch.Tensor:
    """Schatten-1 distance between the encodings of ``features`` and ``perturbed``.

    Raises
    ------
    ValueError
        If ``encoding`` is not ``angle``, ``dense`` or ``amplitude``.
    """
    if encoding == "angle":
        overlap = product_overlap(angle_encoding(features), angle_encoding(perturbed))
    elif encoding == "dense":
        overlap = product_overlap(dense_encoding(features), dense_encoding(perturbed))
    elif encoding == "amplitude":
        overlap = (
            amplitude_encoding(features).conj() * amplitude_encoding(perturbed)
        ).sum(-1)
    else:
        raise ValueError(f"Unknown encoding '{encoding}'")
    return pure_trace_norm_distance(overlap)
