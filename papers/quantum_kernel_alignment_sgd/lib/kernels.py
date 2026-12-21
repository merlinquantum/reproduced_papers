"""Fidelity pseudo-kernel between covariant feature-map states.

``k_{a,b}(x, y) = |<psi(x, a)|psi(y, b)>|^2`` where ``a`` and ``b`` are the
``Ry`` angles of the two samples (Eq. for the pseudo-kernel in Sec. 3.2 of the
paper). With ``a == b`` it is the usual fidelity kernel.
"""

from __future__ import annotations

import math

import numpy as np
import torch

from .feature_map import CovariantFeatureMap

EVALUATION_PURPOSES = ("training", "evaluation")


def ry_angles(theta, structures) -> np.ndarray:
    """Return the ``Ry`` angle of each sample: ``theta + pi/2 - structure``.

    Parameters
    ----------
    theta : float or numpy.ndarray
        Trainable kernel parameter, scalar or one value per sample.
    structures : numpy.ndarray
        Structure parameter of each sample (``pi/2`` for stationary data).

    Returns
    -------
    numpy.ndarray
        Angles of shape ``structures.shape``.
    """
    structures = np.asarray(structures, dtype=np.float64)
    return np.asarray(theta, dtype=np.float64) + math.pi / 2 - structures


class FidelityKernel:
    """Evaluate the pseudo-kernel exactly, with shot noise, or with decay.

    Parameters
    ----------
    feature_map : CovariantFeatureMap
        State preparation.
    shots : int or None
        Number of measurement shots per kernel entry. Each entry is then a
        binomial frequency of the all-zero outcome. ``None`` returns the exact
        fidelity.
    fidelity_decay : float
        Global depolarizing model of the fidelity circuit: the measured
        all-zero probability is ``decay * k + (1 - decay) / 2**n``. ``1.0``
        means no noise.
    shot_rng : numpy.random.Generator or None
        Generator for the shot sampling. Required when ``shots`` is set.

    Attributes
    ----------
    evaluations : dict of str to int
        Number of kernel entries (fidelity circuits) evaluated, split into
        ``"training"`` (needed by the learning algorithm) and ``"evaluation"``
        (test and validation predictions made only for reporting).
    """

    def __init__(
        self, feature_map: CovariantFeatureMap, shots, fidelity_decay, shot_rng
    ):
        if shots is not None and shot_rng is None:
            raise ValueError("A shot generator is required when shots is set")
        if not 0.0 <= fidelity_decay <= 1.0:
            raise ValueError(f"fidelity_decay must be in [0, 1], got {fidelity_decay}")
        self.feature_map = feature_map
        self.shots = shots
        self.fidelity_decay = fidelity_decay
        self._shot_rng = shot_rng
        self.evaluations = dict.fromkeys(EVALUATION_PURPOSES, 0)

    def _states(self, features: np.ndarray, angles: np.ndarray) -> torch.Tensor:
        return self.feature_map.states(
            torch.as_tensor(np.atleast_2d(features)),
            torch.as_tensor(np.atleast_1d(angles)),
        )

    def _fidelities(
        self, left_features, left_angles, right_features, right_angles
    ) -> np.ndarray:
        """Return the exact fidelities, shape ``(L, R)``; subclasses override."""
        left_states = self._states(left_features, left_angles)
        right_states = self._states(right_features, right_angles)
        overlaps = left_states.conj() @ right_states.transpose(0, 1)
        return (overlaps.abs() ** 2).to(torch.float64).cpu().numpy()

    def _measure(self, fidelities: np.ndarray) -> np.ndarray:
        if self.fidelity_decay < 1.0:
            uniform = 1.0 / self.feature_map.dimension
            fidelities = (
                self.fidelity_decay * fidelities + (1 - self.fidelity_decay) * uniform
            )
        if self.shots is not None:
            probabilities = np.clip(fidelities, 0.0, 1.0)
            fidelities = self._shot_rng.binomial(self.shots, probabilities) / self.shots
        return fidelities

    def evaluate(
        self, left_features, left_angles, right_features, right_angles, purpose
    ) -> np.ndarray:
        """Return the kernel matrix between two sets of samples.

        Parameters
        ----------
        left_features, right_features : numpy.ndarray
            Arrays of shape ``(L, 2n)`` and ``(R, 2n)``.
        left_angles, right_angles : numpy.ndarray
            ``Ry`` angles of shape ``(L,)`` and ``(R,)``.
        purpose : str
            ``"training"`` or ``"evaluation"``; selects the evaluation counter.

        Returns
        -------
        numpy.ndarray
            Matrix of shape ``(L, R)``.
        """
        fidelities = self._fidelities(
            left_features, left_angles, right_features, right_angles
        )
        self.evaluations[purpose] += fidelities.size
        return self._measure(fidelities)

    def gram(self, features, angles, purpose) -> np.ndarray:
        """Return the symmetric kernel matrix of one set of samples.

        Only the ``M (M - 1) / 2`` entries above the diagonal are estimated and
        counted; the diagonal is 1 and the matrix is mirrored, as a dual solver
        on hardware would do.

        Parameters
        ----------
        features : numpy.ndarray
            Array of shape ``(M, 2n)``.
        angles : numpy.ndarray
            ``Ry`` angles of shape ``(M,)``.
        purpose : str
            ``"training"`` or ``"evaluation"``.

        Returns
        -------
        numpy.ndarray
            Symmetric matrix of shape ``(M, M)`` with unit diagonal.
        """
        fidelities = self._fidelities(features, angles, features, angles)
        upper_rows, upper_columns = np.triu_indices(len(fidelities), k=1)
        self.evaluations[purpose] += len(upper_rows)
        matrix = np.eye(len(fidelities))
        matrix[upper_rows, upper_columns] = self._measure(
            fidelities[upper_rows, upper_columns]
        )
        matrix[upper_columns, upper_rows] = matrix[upper_rows, upper_columns]
        return matrix
