"""Precomputed-kernel SVM helpers and separation metrics."""

from __future__ import annotations

import numpy as np
import pytest
from lib.analysis import (
    chernoff_information,
    class_pair_histograms,
    jensen_shannon,
)
from lib.svm import (
    precomputed_accuracies,
    readout_accuracies,
    tuned_precomputed_accuracy,
)


def ideal_kernel(labels_rows, labels_cols):
    return (labels_rows[:, None] == labels_cols[None, :]).astype(float)


@pytest.mark.parametrize("n_classes", [2, 3])
def test_ideal_kernel_classifies_perfectly(n_classes):
    rng = np.random.default_rng(0)
    y_train = rng.integers(0, n_classes, 60)
    y_test = rng.integers(0, n_classes, 20)
    result = precomputed_accuracies(
        ideal_kernel(y_train, y_train),
        y_train,
        ideal_kernel(y_test, y_train),
        y_test,
        1.0,
    )
    assert result["test_accuracy"] == 1.0


@pytest.mark.parametrize("n_classes", [2, 3])
def test_tuned_c_cross_validates_on_precomputed_kernels(n_classes):
    rng = np.random.default_rng(1)
    y_train = rng.integers(0, n_classes, 80)
    y_test = rng.integers(0, n_classes, 20)
    noise = 0.05 * rng.random((80, 80))
    gram = ideal_kernel(y_train, y_train) + (noise + noise.T) / 2
    result = tuned_precomputed_accuracy(
        gram, y_train, ideal_kernel(y_test, y_train), y_test, [0.1, 1.0, 10.0], seed=0
    )
    assert result["selected_c"] in (0.1, 1.0, 10.0)
    assert result["test_accuracy"] == 1.0


def test_readout_handles_single_class_subsets():
    y_train = np.array([0] * 30 + [1] * 30)
    y_test = np.array([0, 1] * 5)
    results = readout_accuracies(
        ideal_kernel(y_train, y_train),
        y_train,
        ideal_kernel(y_test, y_train),
        y_test,
        [1, 60],
        2,
        1.0,
        0,
    )
    assert results[0]["n_readout"] == 1 and len(results[0]["test_accuracies"]) == 2
    assert results[1]["test_accuracies"] == [1.0, 1.0]


def test_separation_metrics_extremes():
    labels = np.array([0, 0, 1, 1])
    histograms = class_pair_histograms(
        ideal_kernel(labels, labels), labels, labels, square=True
    )
    assert histograms["same_count"] == 4 and histograms["different_count"] == 8
    assert jensen_shannon(histograms["same"], histograms["different"]) == pytest.approx(
        np.log(2)
    )
    assert jensen_shannon([0.5, 0.5], [0.5, 0.5]) == pytest.approx(0.0)
    assert chernoff_information([0.5, 0.5], [0.5, 0.5]) == pytest.approx(0.0, abs=1e-12)
    assert chernoff_information([0.9, 0.1], [0.1, 0.9]) > 0
