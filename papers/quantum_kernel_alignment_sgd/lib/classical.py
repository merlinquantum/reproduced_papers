"""Classical RBF support vector machine baseline (added by this reproduction)."""

from __future__ import annotations

import logging

from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.svm import SVC

from .data import DataSplit

logger = logging.getLogger(__name__)


def run_rbf_svm(
    settings: dict, train: DataSplit, test: DataSplit, seed: int
) -> dict[str, float | str]:
    """Tune an RBF SVM by cross-validation and score it.

    Parameters
    ----------
    settings : dict
        ``{"c_grid": list, "gamma_grid": list, "cv_folds": int}``. ``gamma``
        values may be floats or the sklearn string ``"scale"``.
    train : DataSplit
        Rows used for the grid search and the final fit.
    test : DataSplit
        Held-out rows. May be empty (the 7-qubit file has no test split); then
        only the cross-validated accuracy is reported.
    seed : int
        Seed of the fold shuffling.

    Returns
    -------
    dict
        ``cross_validation_accuracy`` of the selected candidate (optimistic,
        because it was used for selection), ``train_accuracy``,
        ``final_test_accuracy`` (absent without a test split) and the selected
        ``best_c`` and ``best_gamma``.
    """
    folds = StratifiedKFold(
        n_splits=settings["cv_folds"], shuffle=True, random_state=seed
    )
    search = GridSearchCV(
        SVC(kernel="rbf"),
        {"C": settings["c_grid"], "gamma": settings["gamma_grid"]},
        cv=folds,
        scoring="accuracy",
    )
    search.fit(train.features, train.labels)
    metrics: dict[str, float | str] = {
        "cross_validation_accuracy": float(search.best_score_),
        "train_accuracy": float(search.score(train.features, train.labels)),
        "best_c": float(search.best_params_["C"]),
        "best_gamma": str(search.best_params_["gamma"]),
    }
    if len(test) > 0:
        metrics["final_test_accuracy"] = float(search.score(test.features, test.labels))
    return metrics
