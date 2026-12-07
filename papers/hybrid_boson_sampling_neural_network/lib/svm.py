"""SVM classification on precomputed kernels (Eqs. 5, 14, 15)."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from sklearn.metrics import accuracy_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.multiclass import OneVsRestClassifier
from sklearn.svm import SVC


def precomputed_classifier(n_classes: int, c_value: float):
    """Reference choice: ``SVC(kernel='precomputed')``, one-vs-rest when multiclass."""
    base = SVC(kernel="precomputed", C=c_value)
    return OneVsRestClassifier(base) if n_classes > 2 else base


def fit_predict_precomputed(
    gram_train: np.ndarray,
    y_train: np.ndarray,
    gram_test: np.ndarray,
    c_value: float,
) -> np.ndarray:
    """Fit on the training Gram matrix and predict from the test-vs-train kernel.

    A training subset with a single class (possible for tiny readout subsets)
    predicts that class for every test point.
    """
    classes = np.unique(y_train)
    if classes.size < 2:
        return np.full(gram_test.shape[0], classes[0])
    classifier = precomputed_classifier(classes.size, c_value)
    classifier.fit(gram_train, y_train)
    return classifier.predict(gram_test)


def precomputed_accuracies(
    gram_train: np.ndarray,
    y_train: np.ndarray,
    gram_test: np.ndarray,
    y_test: np.ndarray,
    c_value: float,
) -> dict:
    """Test accuracy (Eq. 15) and training-set accuracy for one ``C``."""
    classes = np.unique(y_train)
    classifier = precomputed_classifier(classes.size, c_value)
    classifier.fit(gram_train, y_train)
    return {
        "test_accuracy": float(accuracy_score(y_test, classifier.predict(gram_test))),
        "train_accuracy": float(
            accuracy_score(y_train, classifier.predict(gram_train))
        ),
    }


def tuned_precomputed_accuracy(
    gram_train: np.ndarray,
    y_train: np.ndarray,
    gram_test: np.ndarray,
    y_test: np.ndarray,
    c_grid: Sequence[float],
    seed: int,
    folds: int = 5,
) -> dict:
    """Select ``C`` by stratified k-fold CV on the training kernel only, then test.

    Parameters
    ----------
    c_grid : sequence of float
        Candidate ``C`` values.
    seed : int
        Seed of the fold shuffle.
    folds : int
        Number of CV folds. Default value is 5.
    """
    classes = np.unique(y_train)
    estimator = precomputed_classifier(classes.size, 1.0)
    key = "estimator__C" if classes.size > 2 else "C"
    search = GridSearchCV(
        estimator,
        {key: list(c_grid)},
        cv=StratifiedKFold(folds, shuffle=True, random_state=seed),
        scoring="accuracy",
        n_jobs=1,
    )
    search.fit(gram_train, y_train)
    return {
        "test_accuracy": float(accuracy_score(y_test, search.predict(gram_test))),
        "selected_c": float(search.best_params_[key]),
        "cv_accuracy": float(search.best_score_),
        "cv_results": {
            "C": [float(value) for value in c_grid],
            "mean_test_score": [
                float(v) for v in search.cv_results_["mean_test_score"]
            ],
        },
    }


def readout_accuracies(
    gram_train: np.ndarray,
    y_train: np.ndarray,
    gram_test: np.ndarray,
    y_test: np.ndarray,
    readout_points: Sequence[int],
    repeats: int,
    c_value: float,
    seed: int,
) -> list[dict]:
    """Fig. 6: SVM fitted on ``N_readout`` random training points.

    Assumption (LOG.md, Reproducibility Assessment): the trained network is
    unchanged; the SVM is refitted on the kernel restricted to a uniformly random
    subset of the training points, and each test point needs only its kernel
    with that subset.
    """
    rng = np.random.RandomState(seed)
    results = []
    for n_points in readout_points:
        n_points = int(min(n_points, len(y_train)))
        accuracies = []
        for _ in range(repeats):
            subset = rng.choice(len(y_train), size=n_points, replace=False)
            predictions = fit_predict_precomputed(
                gram_train[np.ix_(subset, subset)],
                y_train[subset],
                gram_test[:, subset],
                c_value,
            )
            accuracies.append(float(accuracy_score(y_test, predictions)))
        results.append({"n_readout": n_points, "test_accuracies": accuracies})
    return results


__all__ = [
    "fit_predict_precomputed",
    "precomputed_accuracies",
    "precomputed_classifier",
    "readout_accuracies",
    "tuned_precomputed_accuracy",
]
