"""Monte-Carlo check of the Haar gradient variance (Grant et al., Eq. 6 / 33).

For ``E(U) = <0| U^dagger H U |0>`` and the tangent direction ``Z = i U M`` with
``M`` Hermitian, the derivative is ``i <0| [U^dagger H U, M] |0>`` (Eq. 17). Over
the Haar measure its mean is zero (Eq. 20) and its variance is

    2 ((M^2)_00 - (M_00)^2) / (N^2 - 1) * (Tr(H^2) - Tr(H)^2 / N)      (Eq. 33)

with ``N = 2**num_qubits``. This module samples Haar unitaries and compares the
sample variance with the formula for ``H = Z_0 Z_1`` and ``M = X_0``.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import torch

from .observables import zz_diagonal
from .statevector import complex_dtype_for

logger = logging.getLogger(__name__)


def sample_haar_columns(
    num_samples: int,
    dimension: int,
    num_columns: int,
    generator: torch.Generator,
    complex_dtype: torch.dtype,
) -> torch.Tensor:
    """Draw the first ``num_columns`` columns of Haar-random unitaries.

    Uses the QR decomposition of a complex Ginibre matrix with the phases of the
    diagonal of ``R`` absorbed into ``Q`` (Mezzadri, 2007); without that phase
    fix the distribution is not Haar. Any fixed set of ``k`` columns of a Haar
    unitary has the distribution of these ``k`` columns, so the full matrix is
    never built.

    Parameters
    ----------
    num_samples : int
        Number of unitaries.
    dimension : int
        Matrix dimension ``N``.
    num_columns : int
        Number of orthonormal columns to draw.
    generator : torch.Generator
        CPU generator.
    complex_dtype : torch.dtype
        Complex dtype of the result.

    Returns
    -------
    torch.Tensor
        Complex tensor ``(num_samples, dimension, num_columns)`` on the CPU.
    """
    shape = (num_samples, dimension, num_columns)
    ginibre = torch.complex(
        torch.randn(shape, generator=generator, dtype=torch.float64),
        torch.randn(shape, generator=generator, dtype=torch.float64),
    )
    unitary, upper = torch.linalg.qr(ginibre)
    diagonal = torch.diagonal(upper, dim1=1, dim2=2)
    return (unitary * (diagonal / diagonal.abs())[:, None, :]).to(complex_dtype)


def haar_gradient_variance_formula(
    generator_matrix: torch.Tensor, observable_diagonal: torch.Tensor
) -> float:
    """Evaluate Eq. 33 for a diagonal observable.

    Parameters
    ----------
    generator_matrix : torch.Tensor
        Hermitian ``M`` of shape ``(N, N)``.
    observable_diagonal : torch.Tensor
        Diagonal of ``H``, shape ``(N,)``.

    Returns
    -------
    float
        Predicted variance of the gradient over the Haar measure.
    """
    dimension = observable_diagonal.shape[0]
    generator_00 = generator_matrix[0, 0].real
    generator_squared_00 = (generator_matrix @ generator_matrix)[0, 0].real
    trace_h = observable_diagonal.sum()
    trace_h_squared = (observable_diagonal**2).sum()
    return float(
        2
        * (generator_squared_00 - generator_00**2)
        / (dimension**2 - 1)
        * (trace_h_squared - trace_h**2 / dimension)
    )


def run_haar_check(
    cfg: dict[str, Any],
    run_dir: Path,
    real_dtype: torch.dtype,
    device: torch.device,
) -> dict[str, Any]:
    """Compare sampled and analytic Haar gradient variances.

    Parameters
    ----------
    cfg : dict
        Resolved configuration. Uses ``seed``, ``circuit.num_qubits`` (list, each
        at least 2) and ``haar.num_samples``.
    run_dir : pathlib.Path
        Run directory (no extra artifact is written; results go to
        ``metrics.json``).
    real_dtype : torch.dtype
        Real dtype of the simulation.
    device : torch.device
        Device of the simulation.

    Returns
    -------
    dict
        Per qubit count: sample mean, sample variance, the Eq. 33 value, their
        ratio and the relative standard error expected for the sample variance
        of a Gaussian-like variable, ``sqrt(2 / (samples - 1))``.
    """
    seed = int(cfg["seed"])
    num_samples = int(cfg["haar"]["num_samples"])
    complex_dtype = complex_dtype_for(real_dtype)
    pauli_x = torch.tensor([[0, 1], [1, 0]], dtype=complex_dtype, device=device)
    logger.info("DATASET_READY | dataset=none | split=none | images=0")

    results: dict[str, Any] = {}
    for num_qubits in cfg["circuit"]["num_qubits"]:
        dimension = 2**num_qubits
        logger.info(
            "EVALUATION_STARTED | check=haar_variance | qubits=%d | samples=%d",
            num_qubits,
            num_samples,
        )
        observable_diagonal = zz_diagonal(num_qubits, (0, 1), real_dtype, device)
        generator_matrix = torch.kron(
            pauli_x,
            torch.eye(dimension // 2, dtype=complex_dtype, device=device),
        )
        columns = sample_haar_columns(
            num_samples,
            dimension,
            2,
            torch.Generator().manual_seed(seed + num_qubits),
            complex_dtype,
        ).to(device)
        # gradient = i <0|[A, M]|0> = -2 Im <0| A M |0> with A = U^dagger H U,
        # and <0| A M |0> = (U|0>)^dagger H (U M |0>). M = X_0 maps |0> to the
        # basis state |10...0>, so U|0> and U M|0> are two distinct columns of
        # U, i.e. two Haar-random orthonormal vectors.
        evolved_zero = columns[:, :, 0]
        evolved_generator_zero = columns[:, :, 1]
        matrix_element = (
            evolved_zero.conj() * observable_diagonal * evolved_generator_zero
        ).sum(dim=1)
        gradients = -2 * matrix_element.imag
        sample_variance = float(gradients.var())
        predicted_variance = haar_gradient_variance_formula(
            generator_matrix, observable_diagonal
        )
        results[str(num_qubits)] = {
            "dimension": dimension,
            "sample_mean": float(gradients.mean()),
            "sample_variance": sample_variance,
            "formula_variance": predicted_variance,
            "ratio_sample_to_formula": sample_variance / predicted_variance,
            "relative_standard_error_estimate": (2 / (num_samples - 1)) ** 0.5,
        }
        logger.info(
            "EVALUATION_COMPLETED | check=haar_variance | qubits=%d | "
            "sample_variance=%.6e | formula_variance=%.6e | ratio=%.4f",
            num_qubits,
            sample_variance,
            predicted_variance,
            sample_variance / predicted_variance,
        )
    return {
        "experiment": "haar_check",
        "num_samples": num_samples,
        "observable": "Z0 Z1",
        "generator": "X0",
        "qubit_counts": results,
    }
