"""Permanents of row/column-repeated submatrices (Eqs. 10-11, Table 1)."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from thewalrus import perm


def permanent(matrix: np.ndarray) -> complex:
    """Exact permanent by Ryser's formula, O(2^n n) (Sec. 4.1, ref. [52]).

    The permanent of a 0 x 0 matrix is 1, which the Lemma 1 sum needs when
    r = 0 or r = n.
    """
    matrix = np.asarray(matrix, dtype=np.complex128)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError(f"Permanent needs a square matrix, got shape {matrix.shape}")
    if matrix.shape[0] == 0:
        return 1.0 + 0.0j
    return complex(perm(matrix, method="ryser"))


def repeated_indices(multiplicities: Sequence[int]) -> np.ndarray:
    """Expand multiplicities ``(s_1, ..., s_m)`` into ``[0]*s_1 + [1]*s_2 + ...``."""
    return np.repeat(
        np.arange(len(multiplicities)), np.asarray(multiplicities, dtype=int)
    )


def repeated_submatrix(
    matrix: np.ndarray,
    row_multiplicities: Sequence[int],
    column_multiplicities: Sequence[int],
) -> np.ndarray:
    """Build ``M_{s,t}``: row i repeated s_i times, column j repeated t_j times.

    This is the paper's ``U_{s,t}`` (Eq. 10). A zero multiplicity removes the
    row or column.
    """
    if len(row_multiplicities) != matrix.shape[0]:
        raise ValueError("Row multiplicities must match the number of rows")
    if len(column_multiplicities) != matrix.shape[1]:
        raise ValueError("Column multiplicities must match the number of columns")
    rows = repeated_indices(row_multiplicities)
    columns = repeated_indices(column_multiplicities)
    return matrix[np.ix_(rows, columns)]
