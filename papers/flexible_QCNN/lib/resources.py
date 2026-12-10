"""Resource accounting for the ``resource-audit`` experiment (claims C4 and C5).

Qubit counts are read from the circuits that ``lib/circuits.py`` actually
builds. They are compared with the paper's formulas (Sec. IV B, Tables I-II).
Logarithms are base 2 with ceilings, as in the paper.
"""

from __future__ import annotations

import math

import numpy as np

from .circuits import build_conv_circuit, build_pool_circuit, register_sizes
from .qcnnfs import output_side


def clog2(value: int) -> int:
    """``ceil(log2(value))`` with ``clog2(1) = 0``, as written in the paper."""
    return math.ceil(math.log2(value)) if value > 1 else 0


def paper_working_memory(
    image_side: int, conv_side: int, qae_bits: int
) -> dict[str, int]:
    """Working-memory qubit formulas of Sec. IV B and Table II.

    Parameters
    ----------
    image_side : int
        M.
    conv_side : int
        M'.
    qae_bits : int
        ``log(1/eps)``.

    Returns
    -------
    dict
        ``full`` = ``6 ceil(log M) + 6 ceil(log M') + 6 + 2 log(1/eps)`` and
        ``reduced`` = ``4 ceil(log M) + 4 ceil(log M') + 6 + 2 log(1/eps)``.
    """
    log_m, log_mp = clog2(image_side), clog2(conv_side)
    return {
        "full": 6 * log_m + 6 * log_mp + 6 + 2 * qae_bits,
        "reduced": 4 * log_m + 4 * log_mp + 6 + 2 * qae_bits,
    }


def paper_conv_table1(
    image_side: int, stride: int, angle_bits: int, qae_bits: int
) -> dict[str, int]:
    """Conv-layer rows of Table I (required qubits per step group)."""
    log_m = clog2(image_side)
    return {
        "indexing_S1.0-S1.3": 6 * log_m + clog2(stride),
        "loading_S1.4-S1.5": 6 * log_m + angle_bits + 3,
        "extracting_S1.6-S1.9": 6 * log_m + 3 + qae_bits,
    }


def built_conv_qubits(
    image_side: int,
    kernel_size: int,
    stride: int,
    angle_bits: int,
    qae_bits: int,
    seed: int = 0,
) -> dict[str, int]:
    """Qubits per register of the conv circuit built with the Fig. 2 (QRAM) loader.

    A random unit-norm image and kernel are used, because qubit counts do not
    depend on the data. The QAE register c8 (``qae_bits``) is added to the
    total.
    """
    rng = np.random.default_rng(seed)
    image = rng.random((image_side, image_side))
    image /= np.linalg.norm(image)
    kernel = rng.normal(size=(kernel_size, kernel_size))
    conv = build_conv_circuit(
        image, kernel, stride, loading="qram", angle_bits=angle_bits
    )
    sizes = register_sizes(conv.registers)
    sizes["c8"] = qae_bits
    sizes["total"] = sum(sizes.values())
    return sizes


def built_pool_qubits(
    conv_side: int, pool_size: int, pool_stride: int, feature_bits: int, qae_bits: int
) -> dict[str, int]:
    """Qubits per register of the pooling circuit, plus a QAE register."""
    features = np.zeros((conv_side, conv_side))
    pool = build_pool_circuit(features, pool_size, pool_stride, feature_bits)
    sizes = register_sizes(pool.registers)
    sizes["qae"] = qae_bits
    sizes["total"] = sum(sizes.values())
    return sizes


def pooling_error_amplification(conv_side: int, pool_size: int) -> float:
    """Factor turning an amplitude error into an error on ``r''`` (Eq. 25).

    ``r'' = 2 M'^2 N'^2 sin^2(theta') - N'^2``, so
    ``d r'' = 2 M'^2 N'^2 d(sin^2 theta')``. The pooled good-branch probability is
    at most ``1 / M'^2``, so QAE must resolve a probability that shrinks as
    the feature map grows.
    """
    return 2.0 * conv_side**2 * pool_size**2


def qae_bits_for_pool_precision(
    conv_side: int, pool_size: int, target_error: float
) -> int:
    """Smallest t with ``2 M'^2 N'^2 * eps_a <= target_error`` (for the average).

    The standard QAE error bound (Brassard et al. Thm. 12, k = 1) is
    ``eps_a <= 2 pi sqrt(a(1 - a)) / T + pi^2 / T^2``. Here it is evaluated at
    the largest pooled amplitude ``a = 1 / M'^2``, and the error is quoted on
    the window *average* ``r'' / N'^2``.
    """
    amplitude = 1.0 / conv_side**2
    for bits in range(1, 40):
        grid = 2**bits
        eps_a = (
            2 * math.pi * math.sqrt(amplitude * (1 - amplitude)) / grid
            + math.pi**2 / grid**2
        )
        if (
            pooling_error_amplification(conv_side, pool_size) * eps_a / pool_size**2
            <= target_error
        ):
            return bits
    raise ValueError("No t below 40 reaches the target error.")


def audit_row(
    image_side: int,
    kernel_size: int,
    stride: int,
    pool_size: int,
    pool_stride: int,
    angle_bits: int,
    qae_bits: int,
    feature_bits: int,
) -> dict:
    """One ``resource-audit`` row comparing built circuits with the paper's formulas."""
    conv_side = output_side(image_side, kernel_size, stride)
    conv = built_conv_qubits(image_side, kernel_size, stride, angle_bits, qae_bits)
    pool = built_pool_qubits(conv_side, pool_size, pool_stride, feature_bits, qae_bits)
    return {
        "M": image_side,
        "N": kernel_size,
        "s": stride,
        "N_pool": pool_size,
        "s_pool": pool_stride,
        "M_conv": conv_side,
        "L": angle_bits,
        "t": qae_bits,
        "feature_bits": feature_bits,
        "conv_registers": conv,
        "pool_registers": pool,
        "paper_table1_conv": paper_conv_table1(
            image_side, stride, angle_bits, qae_bits
        ),
        "paper_working_memory": paper_working_memory(image_side, conv_side, qae_bits),
        "pool_error_amplification": pooling_error_amplification(conv_side, pool_size),
        "qae_bits_for_pool_avg_error_0.05": qae_bits_for_pool_precision(
            conv_side, pool_size, 0.05
        ),
    }
