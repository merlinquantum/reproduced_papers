"""Theoretical consistency checks of the paper's SVM prescriptions (Algorithms 2-5).

Post-handoff extension E8-theory (LOG.md). No classifier is trained and no
feature map is invented. The checks test properties that Algorithms 2-5
need for *any* feature map, so random adaptive devices can falsify them:

- T1 (Eq. 24, Algorithms 2-3): Eq. 24 as written applies the unitary U^p for
  a fixed p and measures every mode. Algorithms 2-3 estimate the label
  probability *conditioned* on the adaptive outcome p (post-selection,
  Eq. 25). Are the two equal?
- T2 (Def. 2, Eq. 39): is the normalised overlap kernel a valid kernel?
- T3 (Algorithm 4 with Algorithm 1 as printed): is the Gram matrix that
  training actually estimates a valid kernel?
- T4 (Algorithm 5 vs Algorithm 4): does prediction use the training kernel?

Convention: the binning observable N acts on the final outcome s of the m-k
unmeasured modes, and the trainable interferometer BS(theta) acts on those
modes after U_k (the measured modes no longer exist). See LOG.md for the
reading and its justification.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from .adaptive import (
    AdaptiveInterferometer,
    haar_unitary,
    make_device,
    simulate_branches,
)
from .estimators import algorithm1_success_probabilities
from .fock import (
    FockState,
    apply_interferometer,
    fock_basis,
    inner_product,
    squared_norm,
)

Binning = dict[tuple[int, ...], int]


def random_binning(num_modes: int, num_photons: int, seed: int) -> Binning:
    """Seeded random g: final outcome s (any photon count <= n) -> {-1, +1}."""
    rng = np.random.default_rng([seed, 24])
    outcomes = [
        s for photons in range(num_photons + 1) for s in fock_basis(num_modes, photons)
    ]
    return {
        s: int(v)
        for s, v in zip(outcomes, rng.choice([-1, 1], size=len(outcomes)), strict=True)
    }


def _label_one_probability(
    state: Mapping[tuple[int, ...], complex], binning: Binning
) -> float:
    return float(sum(abs(a) ** 2 for s, a in state.items() if binning[s] == 1))


def conditional_label_probability(
    device: AdaptiveInterferometer,
    trainable: np.ndarray,
    binning: Binning,
    outcome: tuple[int, ...],
) -> float:
    """Pr(y = +1 | p): what Algorithms 2-3 estimate by post-selection (Eq. 25).

    ``<psi_p| B^dagger Pi_+ B |psi_p> / Pr_adap[p]``, with B acting on the m-k
    unmeasured modes of the branch state |psi_p> (Eq. 33).
    """
    branch = simulate_branches(device)[outcome]
    rotated = apply_interferometer(branch, trainable)
    return _label_one_probability(rotated, binning) / squared_norm(branch)


def eq24_literal_label_probability(
    device: AdaptiveInterferometer,
    trainable: np.ndarray,
    binning: Binning,
    outcome: tuple[int, ...],
) -> float:
    """Eq. 24 read literally: Tr[Pi_+ BS U^p |t><t| U^p^dagger BS^dagger].

    U^p is the fixed m x m unitary of Eq. 13 for this p. The whole state is
    kept, with no projection on the adaptive outcome, and N bins the final
    outcome s of every component.
    """
    k = device.num_adaptive
    full = np.eye(device.num_modes, dtype=complex)
    full[k:, k:] = trainable
    state: FockState = apply_interferometer(
        {device.input_state: 1.0 + 0.0j}, full @ device.unitary_for_outcome(outcome)
    )
    return float(sum(abs(a) ** 2 for occ, a in state.items() if binning[occ[k:]] == 1))


def device_with_trainable_stage(
    device: AdaptiveInterferometer, trainable: np.ndarray
) -> AdaptiveInterferometer:
    """The adaptive device followed by B on the unmeasured modes (B U_k as the last stage)."""
    k = device.num_adaptive

    def factory(stage: int, prefix: tuple[int, ...], dimension: int) -> np.ndarray:
        base = device.stage_unitary(stage, prefix)
        return trainable @ base if stage == k else base

    return AdaptiveInterferometer(
        device.num_modes, device.num_photons, k, device.seed, stage_factory=factory
    )


def simulate_algorithm23(
    device: AdaptiveInterferometer,
    trainable: np.ndarray,
    binning: Binning,
    outcome: tuple[int, ...],
    num_post_selected: int,
    rng: np.random.Generator,
) -> float:
    """Algorithm 2-3 estimate c_+ / T: the label frequency over T runs with adaptive outcome p.

    The joint outcome distribution comes from the device with B appended as
    its last stage, simulated by the oracle (a different code path from
    ``conditional_label_probability``).
    """
    branches = simulate_branches(device_with_trainable_stage(device, trainable))
    branch = branches[outcome]
    probability = _label_one_probability(branch, binning) / squared_norm(branch)
    return rng.binomial(num_post_selected, probability) / num_post_selected


def kernel_points(
    num_modes: int, num_photons: int, num_adaptive: int, seeds: list[int], detected: int
) -> list[tuple[AdaptiveInterferometer, tuple[int, ...]]]:
    """Data points (device_l, p_l): seeded Haar devices, each with its most probable outcome of r = ``detected``."""
    points = []
    for seed in seeds:
        device = make_device(num_modes, num_photons, num_adaptive, seed, "full_prefix")
        branches = simulate_branches(device)
        candidates = [p for p in fock_basis(num_adaptive, detected) if p in branches]
        outcome = max(candidates, key=lambda p: squared_norm(branches[p]))
        points.append((device, outcome))
    return points


def kernel_matrices(
    points: list[tuple[AdaptiveInterferometer, tuple[int, ...]]],
) -> dict[str, np.ndarray]:
    """Return the normalised kernel O (Eq. 39), Algorithm 4's Gram matrix K and Algorithm 5's F.

    - ``O[l, l']`` is the normalised overlap of the branch states.
    - ``K[l, l']`` is the success probability of Algorithm 1 (two-interferometer
      form) preparing from point l and testing with point l', as in
      Algorithm 4: run U_l^{p_l}, then Algorithm 1 with (U_l^{p_l}, U_l'^{p_l'}).
    - ``F[l, l']`` is what Algorithm 5 computes for training point l' used as
      the test input x: prepare from x = l', test with U_l.
    Every entry of K and F is a Fock-space simulation of the protocol, not a
    closed form.
    """
    size = len(points)
    branches = [simulate_branches(device)[outcome] for device, outcome in points]
    probabilities = [squared_norm(b) for b in branches]
    overlap = np.zeros((size, size))
    training = np.zeros((size, size))
    prediction = np.zeros((size, size))
    for row in range(size):
        for col in range(size):
            overlap[row, col] = abs(
                inner_product(branches[row], branches[col])
            ) ** 2 / (probabilities[row] * probabilities[col])
            device_r, outcome_r = points[row]
            device_c, outcome_c = points[col]
            training[row, col] = algorithm1_success_probabilities(
                device_r, device_c, outcome_r, outcome_c
            )["success_given_p"]
            prediction[row, col] = algorithm1_success_probabilities(
                device_c, device_r, outcome_c, outcome_r
            )["success_given_p"]
    return {
        "overlap": overlap,
        "training": training,
        "prediction": prediction,
        "probabilities": np.array(probabilities),
    }


def kernel_diagnostics(matrix: np.ndarray) -> dict[str, float]:
    """Symmetry, diagonal and spectrum diagnostics for a candidate Gram matrix."""
    symmetric_part = (matrix + matrix.T) / 2
    return {
        "max_asymmetry": float(np.max(np.abs(matrix - matrix.T))),
        "relative_asymmetry": float(
            np.linalg.norm(matrix - matrix.T) / np.linalg.norm(matrix)
        ),
        "diagonal_min": float(np.min(np.diag(matrix))),
        "diagonal_max": float(np.max(np.diag(matrix))),
        "min_eigenvalue_symmetric_part": float(
            np.min(np.linalg.eigvalsh(symmetric_part))
        ),
        "max_eigenvalue_symmetric_part": float(
            np.max(np.linalg.eigvalsh(symmetric_part))
        ),
    }


def haar_trainable(dimension: int, seed: int) -> np.ndarray:
    """Seeded Haar B = BS(theta) on the unmeasured modes."""
    return haar_unitary(dimension, [seed, 2024])
