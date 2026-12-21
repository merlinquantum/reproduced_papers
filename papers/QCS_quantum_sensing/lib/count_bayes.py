"""Bayes-optimal post-processing of ``S``-shot outcome counts (Phase 5 control B-C34).

The paper's 2-qubit sensors feed ``S``-shot outcome frequencies to a trained MLP.
To check that the MLP read-out is not what limits a sensor, this module replaces
it with the plug-in Bayes-optimal classifier on the multinomial outcome counts:

    P(n | c) = mean over training inputs u of class c of Multinomial(n; S, p(u))
    decision(n) = argmax_c  prior_c * P(n | c)

and reports the exact expected error over shot noise on an evaluation split:

    error = mean over inputs u of sum_n Multinomial(n; S, p(u)) * 1[decision(n) != y(u)].

Only training inputs define the decision rule, so validation and test errors are
held-out estimates. ``p(u)`` are the sensor's exact outcome probabilities
(``joint_probabilities``). The number of count patterns is C(S + K - 1, K - 1)
for ``K`` outcomes, so this is tractable for 2 qubits (K = 4) up to S = 64.
"""

from __future__ import annotations

from math import comb

import numpy as np
from scipy.special import gammaln, logsumexp

# Probabilities below this floor are clamped before taking logs; a zero-count
# outcome then contributes exactly 0 to the log-likelihood.
_PROBABILITY_FLOOR = 1e-300


def count_patterns(num_outcomes: int, num_shots: int) -> np.ndarray:
    """All outcome-count vectors of ``num_shots`` shots over ``num_outcomes`` outcomes.

    Parameters
    ----------
    num_outcomes : int
        Number of measurement outcomes ``K``.
    num_shots : int
        Shots per inference ``S``.

    Returns
    -------
    numpy.ndarray
        Integer array of shape ``(C(S + K - 1, K - 1), K)``; each row sums to ``S``.
    """
    if num_outcomes == 1:
        return np.array([[num_shots]], dtype=np.int64)
    rows = [
        np.concatenate(([first], rest))
        for first in range(num_shots, -1, -1)
        for rest in count_patterns(num_outcomes - 1, num_shots - first)
    ]
    patterns = np.array(rows, dtype=np.int64)
    assert patterns.shape[0] == comb(num_shots + num_outcomes - 1, num_outcomes - 1)
    return patterns


def log_multinomial_pmf(patterns: np.ndarray, probs: np.ndarray) -> np.ndarray:
    """Log multinomial probabilities, shape ``(num_patterns, num_inputs)``.

    Parameters
    ----------
    patterns : numpy.ndarray
        Count vectors ``(num_patterns, K)``, each summing to ``S``.
    probs : numpy.ndarray
        Outcome probabilities ``(num_inputs, K)``.
    """
    num_shots = int(patterns[0].sum())
    log_coefficient = gammaln(num_shots + 1) - gammaln(patterns + 1).sum(axis=1)
    log_probs = np.log(np.clip(probs, _PROBABILITY_FLOOR, None))
    return log_coefficient[:, None] + patterns @ log_probs.T


def bayes_decisions(
    patterns: np.ndarray,
    train_probs: np.ndarray,
    train_labels: np.ndarray,
    num_classes: int,
    chunk_size: int = 4096,
) -> np.ndarray:
    """Plug-in Bayes decision for every count pattern.

    Parameters
    ----------
    patterns : numpy.ndarray
        Count vectors ``(num_patterns, K)``.
    train_probs : numpy.ndarray
        Exact outcome probabilities of the training inputs ``(num_train, K)``.
    train_labels : numpy.ndarray
        Integer class labels of the training inputs.
    num_classes : int
        Number of classes.
    chunk_size : int
        Patterns processed at once (memory bound). Default value is 4096.

    Returns
    -------
    numpy.ndarray
        Class decision per pattern, ties broken toward the lowest class index.

    Raises
    ------
    ValueError
        If a class has no training input.
    """
    counts = np.bincount(train_labels, minlength=num_classes)
    if np.any(counts == 0):
        raise ValueError("Every class needs at least one training input")
    log_priors = np.log(counts / counts.sum())
    decisions = np.empty(patterns.shape[0], dtype=np.int64)
    for start in range(0, patterns.shape[0], chunk_size):
        block = patterns[start : start + chunk_size]
        log_pmf = log_multinomial_pmf(block, train_probs)
        log_posterior = np.stack(
            [
                logsumexp(log_pmf[:, train_labels == c], axis=1)
                - np.log(counts[c])
                + log_priors[c]
                for c in range(num_classes)
            ],
            axis=1,
        )
        decisions[start : start + chunk_size] = np.argmax(log_posterior, axis=1)
    return decisions


def expected_error(
    patterns: np.ndarray,
    decisions: np.ndarray,
    probs: np.ndarray,
    labels: np.ndarray,
    chunk_size: int = 4096,
) -> float:
    """Exact expected classification error over shot noise on an evaluation split.

    Parameters
    ----------
    patterns : numpy.ndarray
        Count vectors ``(num_patterns, K)``.
    decisions : numpy.ndarray
        Class decision per pattern (from :func:`bayes_decisions`).
    probs : numpy.ndarray
        Exact outcome probabilities of the evaluation inputs ``(num_inputs, K)``.
    labels : numpy.ndarray
        Integer class labels of the evaluation inputs.
    chunk_size : int
        Patterns processed at once. Default value is 4096.

    Returns
    -------
    float
        Mean over inputs of the probability that the decision is wrong, in [0, 1].
    """
    probability_correct = np.zeros(probs.shape[0])
    for start in range(0, patterns.shape[0], chunk_size):
        block = patterns[start : start + chunk_size]
        pmf = np.exp(log_multinomial_pmf(block, probs))
        hits = decisions[start : start + chunk_size][:, None] == labels[None, :]
        probability_correct += (pmf * hits).sum(axis=0)
    return float(1.0 - probability_correct.mean())
