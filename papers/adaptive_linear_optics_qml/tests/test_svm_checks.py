"""Tests of the Algorithms 2-5 consistency checks (post-handoff extension E8-theory)."""

from __future__ import annotations

import numpy as np
from adaptive_linear_optics_qml.lib import svm_checks
from adaptive_linear_optics_qml.lib.adaptive import make_device, simulate_branches
from adaptive_linear_optics_qml.lib.fock import squared_norm


def _device_and_parts(seed: int = 3):
    device = make_device(5, 3, 2, seed, "full_prefix")
    trainable = svm_checks.haar_trainable(3, seed)
    binning = svm_checks.random_binning(3, 3, seed)
    return device, trainable, binning


def test_binning_covers_every_final_outcome_with_signs():
    binning = svm_checks.random_binning(3, 3, seed=1)
    assert len(binning) == 1 + 3 + 6 + 10  # all s on 3 modes with 0..3 photons
    assert set(binning.values()) <= {-1, 1}


def test_label_probabilities_are_probabilities():
    device, trainable, binning = _device_and_parts()
    for outcome in simulate_branches(device):
        for value in (
            svm_checks.conditional_label_probability(
                device, trainable, binning, outcome
            ),
            svm_checks.eq24_literal_label_probability(
                device, trainable, binning, outcome
            ),
        ):
            assert -1e-12 <= value <= 1 + 1e-12


def test_conditional_probability_matches_branch_with_appended_stage():
    device, trainable, binning = _device_and_parts()
    appended = svm_checks.device_with_trainable_stage(device, trainable)
    branches = simulate_branches(appended)
    for outcome, branch in branches.items():
        direct = sum(
            abs(a) ** 2 for s, a in branch.items() if binning[s] == 1
        ) / squared_norm(branch)
        assert (
            abs(
                direct
                - svm_checks.conditional_label_probability(
                    device, trainable, binning, outcome
                )
            )
            < 1e-12
        )


def test_all_plus_binning_gives_probability_one_in_both_readings():
    """With an all-+1 binning both readings give probability 1, a known-answer check."""
    device, trainable, _ = _device_and_parts()
    all_plus = dict.fromkeys(svm_checks.random_binning(3, 3, seed=0), 1)
    for outcome in list(simulate_branches(device))[:3]:
        assert (
            abs(
                svm_checks.eq24_literal_label_probability(
                    device, trainable, all_plus, outcome
                )
                - 1
            )
            < 1e-12
        )
        assert (
            abs(
                svm_checks.conditional_label_probability(
                    device, trainable, all_plus, outcome
                )
                - 1
            )
            < 1e-12
        )


def test_kernel_matrices_relations():
    points = svm_checks.kernel_points(5, 3, 1, seeds=[0, 1, 2, 3], detected=1)
    matrices = svm_checks.kernel_matrices(points)
    overlap, training, prediction = (
        matrices["overlap"],
        matrices["training"],
        matrices["prediction"],
    )
    assert np.allclose(overlap, overlap.T, atol=1e-12)
    assert np.allclose(np.diag(overlap), 1.0, atol=1e-12)
    assert np.min(np.linalg.eigvalsh(overlap)) >= -1e-12
    # Algorithm 4 estimates Pr[p_l'] * O (column scaling); Algorithm 5 gives its transpose.
    assert np.allclose(
        training, overlap * matrices["probabilities"][None, :], atol=1e-12
    )
    assert np.allclose(prediction, training.T, atol=1e-12)
    assert np.allclose(np.diag(training), matrices["probabilities"], atol=1e-12)


def test_kernel_diagnostics_on_known_matrices():
    identity = svm_checks.kernel_diagnostics(np.eye(3))
    assert identity["max_asymmetry"] == 0.0
    assert identity["min_eigenvalue_symmetric_part"] == 1.0
    skewed = svm_checks.kernel_diagnostics(np.array([[1.0, 0.5], [0.0, 1.0]]))
    assert abs(skewed["max_asymmetry"] - 0.5) < 1e-15
