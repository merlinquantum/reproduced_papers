"""Exact Bayes-optimal error for single-qubit sensors on 1D interval tasks.

For a single qubit the ``S`` shot outcomes are summarized without loss by the
count ``k`` of ``1`` outcomes, ``k | theta ~ Binomial(S, p1(theta))``. With
classes ``c`` of prior ``pi_c`` and uniform densities on their intervals
(:func:`lib.tasks.interval_task_1d`), the Bayes error is

    P_err = 1 - sum_k max_c pi_c  int p(theta | c) Binom(k; S, p1(theta)) dtheta,

which is the quantity the authors evaluate for Fig. 2 (``CATe_Bayes``) and the
conventional-sensor curve ``pErrQS``. The integral is computed with the
trapezoidal rule on a uniform grid of the task domain.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import binom


def class_densities_on_grid(class_intervals: list, grid: np.ndarray) -> np.ndarray:
    """Normalized uniform class densities ``p(theta | c)`` on ``grid``.

    Returns
    -------
    numpy.ndarray
        Shape ``(num_classes, len(grid))``.
    """
    densities = np.zeros((len(class_intervals), grid.size))
    for label, intervals in enumerate(class_intervals):
        for low, high in intervals:
            densities[label] += (grid >= low) & (grid <= high)
        densities[label] /= np.trapezoid(densities[label], grid)
    return densities


def bayes_error_binomial(
    prob_one: np.ndarray,
    grid: np.ndarray,
    class_intervals: list,
    num_shots: int,
    class_priors: np.ndarray | None = None,
) -> float:
    """Bayes error of classifying from ``k ~ Binomial(num_shots, prob_one(theta))``.

    Parameters
    ----------
    prob_one : numpy.ndarray
        ``P(outcome = 1 | theta)`` evaluated on ``grid``.
    grid : numpy.ndarray
        Uniform grid of the task domain.
    class_intervals : list
        ``class_intervals[c]`` is the list of ``[low, high]`` intervals of class ``c``.
    num_shots : int
        Number of shots ``S``.
    class_priors : numpy.ndarray | None
        Class priors; equal priors if omitted. Default value is None.

    Returns
    -------
    float
        Bayes-optimal classification error in ``[0, 1]``.
    """
    num_classes = len(class_intervals)
    priors = (
        np.full(num_classes, 1.0 / num_classes)
        if class_priors is None
        else np.asarray(class_priors)
    )
    densities = class_densities_on_grid(class_intervals, grid)
    counts = np.arange(num_shots + 1)
    # likelihood[k, j] = Binom(k; S, p1(theta_j)); shape (S + 1, grid)
    likelihood = binom.pmf(
        counts[:, None], num_shots, np.clip(prob_one, 0.0, 1.0)[None, :]
    )
    joint = np.stack(
        [
            priors[c] * np.trapezoid(likelihood * densities[c][None, :], grid, axis=1)
            for c in range(num_classes)
        ]
    )
    return float(1.0 - joint.max(axis=0).sum())


def ramsey_prob_one(
    theta: np.ndarray, phase_offset: float = 3 * np.pi / 8
) -> np.ndarray:
    """Outcome probability of the paper's Ramsey QS, ``x_QS = cos^2(theta - 3 pi / 8)``.

    The offset ``3 pi / 8`` places the steepest slope at the centre of ``[0, pi/4]``
    (paper Sec. III A). Which outcome is called ``1`` does not change the Bayes error.
    """
    return np.cos(theta - phase_offset) ** 2
