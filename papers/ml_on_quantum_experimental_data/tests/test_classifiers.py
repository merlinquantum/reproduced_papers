"""Phase 05: focused tests for the fair classification baselines (LOG.md Fair Baseline Plan)."""

import numpy as np
import pytest
from lib import classifiers, shadows


def _separable(n_per_class: int, dim: int, gap: float, seed: int = 0):
    rng = np.random.default_rng(seed)
    x = np.concatenate(
        [
            rng.normal(gap, 1.0, (n_per_class, dim)),
            rng.normal(-gap, 1.0, (n_per_class, dim)),
        ]
    )
    y = np.array([1] * n_per_class + [0] * n_per_class)
    return x, y


@pytest.mark.parametrize("kernel", ["linear", "rbf"])
def test_feature_svm_learns_separable_data_with_grid_c(kernel):
    x_train, y_train = _separable(10, 20, 2.0, seed=1)
    x_test, y_test = _separable(50, 20, 2.0, seed=2)
    fit = classifiers.feature_svm(x_train, y_train, x_test, kernel)
    assert fit["svm_C"] in classifiers.C_GRID
    assert fit["test_predictions"].shape == y_test.shape
    assert classifiers.classification_error(fit["test_predictions"], y_test) < 0.05


def test_feature_svm_is_deterministic():
    x, y = _separable(10, 5, 0.5, seed=3)
    first = classifiers.feature_svm(x, y, x, "rbf")
    second = classifiers.feature_svm(x, y, x, "rbf")
    np.testing.assert_array_equal(first["test_predictions"], second["test_predictions"])
    assert first["svm_C"] == second["svm_C"]


def test_select_svm_breaks_ties_towards_c_equal_one():
    """Perfectly separable data: every C has LOO accuracy 1, so C = 1 must win."""
    x, y = _separable(8, 3, 10.0, seed=4)
    _, c_value, loo = classifiers.select_svm(x, y, "linear", scale=True)
    assert loo == 1.0
    assert c_value == 1.0


@pytest.mark.parametrize("sign", [1, -1])
def test_threshold_classifier_finds_direction(sign):
    scores = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
    labels = np.array([0, 0, 0, 1, 1, 1]) if sign == 1 else np.array([1, 1, 1, 0, 0, 0])
    fit = classifiers.threshold_classifier(scores, labels, scores)
    np.testing.assert_array_equal(fit["test_predictions"], labels)
    assert fit["sign"] == sign
    assert 0.3 < fit["threshold"] < 0.7


def test_separation_metrics_are_direction_free():
    scores = np.array([0.0, 0.1, 0.2, 1.0, 1.1, 1.2])
    labels = np.array([1, 1, 1, 0, 0, 0])
    metrics = classifiers.separation_metrics(scores, labels)
    assert metrics["auc"] == 1.0
    assert metrics["best_threshold_error"] == 0.0


def test_local_pauli_feature_count_and_product_state_values():
    """3n singles + 9 n_bonds pairs; on |0...0> <Z_i> -> 1 and <Z_i Z_i+1> -> 1."""
    n_qubits, n_snapshots = 4, 4000
    rng = np.random.default_rng(5)
    state = np.zeros(2**n_qubits, dtype=complex)
    state[0] = 1.0
    bits, unitaries = shadows.statevector_shadow(
        state, n_snapshots, shadows.MeasurementNoise(), rng
    )
    for periodic, n_bonds in ((True, n_qubits), (False, n_qubits - 1)):
        features = shadows.local_pauli_features(bits, unitaries, periodic)
        assert features.shape == (3 * n_qubits + 9 * n_bonds,)
    features = shadows.local_pauli_features(bits, unitaries, False)
    singles = features[: 3 * n_qubits].reshape(n_qubits, 3)
    pairs = features[3 * n_qubits :].reshape(n_qubits - 1, 3, 3)
    np.testing.assert_allclose(singles[:, 2], 1.0, atol=0.15)
    np.testing.assert_allclose(singles[:, :2], 0.0, atol=0.15)
    np.testing.assert_allclose(pairs[:, 2, 2], 1.0, atol=0.3)
