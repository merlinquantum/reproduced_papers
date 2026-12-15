"""Phase classifiers: shadow-kernel PCA + RBF SVM (paper Methods, SI 5) and baselines.

Choices for the paper's gaps (LOG.md Strategy and Key Decisions):

- Kernel PCA is centred (standard kernel PCA) and fitted on the training kernel;
  test points are projected with the centred cross-kernel ("inductive"). The
  alternative fits PCA on train + test kernels ("transductive").
- SVM gamma uses scikit-learn ``'scale'`` = 1 / (n_features Var(X)), which
  reproduces the magnitude of the paper's printed alpha (7.87, 18.8).
- SVM ``C`` is selected from ``C_GRID`` by leave-one-out accuracy on the
  training set; ties go to the value closest to 1 (scikit-learn default).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.decomposition import KernelPCA
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import LeaveOneOut, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

C_GRID = (0.1, 1.0, 10.0)


def normalize_gram(
    gram: np.ndarray, diag_rows: np.ndarray, diag_cols: np.ndarray
) -> np.ndarray:
    """``k(a, b) / sqrt(k(a, a) k(b, b))``, the normalization the paper applies to its
    regression kernels (SI 5.1.1), used here for the shadow kernel (LOG.md decision)."""
    return gram / np.sqrt(np.outer(diag_rows, diag_cols))


def select_svm(
    features: np.ndarray, labels: np.ndarray, kernel: str, scale: bool
) -> tuple:
    """Fit an SVM with ``C`` chosen by leave-one-out accuracy; returns (model, C, loo_acc)."""
    best = None
    for c_value in C_GRID:
        steps = [StandardScaler()] if scale else []
        model = make_pipeline(*steps, SVC(kernel=kernel, C=c_value, gamma="scale"))
        score = cross_val_score(model, features, labels, cv=LeaveOneOut()).mean()
        key = (score, -abs(np.log10(c_value)))
        if best is None or key > best[0]:
            best = (key, c_value, model)
    (score, _), c_value, model = best
    model.fit(features, labels)
    return model, c_value, float(score)


@dataclass
class ShadowKernelClassifier:
    """Shadow-kernel kernel PCA (2 components) followed by an RBF SVM."""

    n_components: int = 2
    pca_mode: str = "inductive"

    def fit_predict(
        self,
        gram_train: np.ndarray,
        gram_test_train: np.ndarray,
        gram_test: np.ndarray,
        train_labels: np.ndarray,
    ) -> dict:
        if self.pca_mode == "inductive":
            pca = KernelPCA(n_components=self.n_components, kernel="precomputed")
            train_proj = pca.fit_transform(gram_train)
            test_proj = pca.transform(gram_test_train)
        elif self.pca_mode == "transductive":
            full = np.block(
                [[gram_train, gram_test_train.T], [gram_test_train, gram_test]]
            )
            pca = KernelPCA(n_components=self.n_components, kernel="precomputed")
            proj = pca.fit_transform(full)
            train_proj, test_proj = proj[: len(gram_train)], proj[len(gram_train) :]
        else:
            raise ValueError(f"unknown pca_mode: {self.pca_mode}")
        model, c_value, loo = select_svm(train_proj, train_labels, "rbf", scale=False)
        svc = model[-1]
        return {
            "train_projection": train_proj,
            "test_projection": test_proj,
            "test_predictions": model.predict(test_proj),
            "svm_C": c_value,
            "svm_gamma": float(svc._gamma),
            "loo_accuracy": loo,
            "model": model,
            "pca": pca,
        }


def feature_svm(train_x, train_y, test_x, kernel: str) -> dict:
    """Standardized feature SVM baseline (local Pauli features)."""
    model, c_value, loo = select_svm(train_x, train_y, kernel, scale=True)
    return {
        "test_predictions": model.predict(test_x),
        "svm_C": c_value,
        "loo_accuracy": loo,
    }


def threshold_classifier(train_scores, train_y, test_scores) -> dict:
    """Best single threshold (either direction) on a scalar score, fitted on train."""
    order = np.sort(np.unique(train_scores))
    candidates = np.concatenate(
        [[order[0] - 1], (order[1:] + order[:-1]) / 2, [order[-1] + 1]]
    )
    best = None
    for threshold in candidates:
        for sign in (1, -1):
            accuracy = np.mean((sign * (train_scores - threshold) > 0) == train_y)
            if best is None or accuracy > best[0]:
                best = (accuracy, threshold, sign)
    _, threshold, sign = best
    return {
        "test_predictions": (sign * (test_scores - threshold) > 0).astype(int),
        "threshold": float(threshold),
        "sign": int(sign),
    }


def classification_error(predictions, labels) -> float:
    return float(np.mean(np.asarray(predictions) != np.asarray(labels)))


def separation_metrics(scores: np.ndarray, labels: np.ndarray) -> dict:
    """AUC (direction-free) and best-threshold error of a 1-D score (Fig. 4 PC1)."""
    auc = roc_auc_score(labels, scores)
    auc = max(auc, 1 - auc)
    order = np.sort(scores)
    thresholds = np.concatenate([[order[0] - 1], (order[1:] + order[:-1]) / 2])
    best_error = min(
        min(np.mean((scores > t) != labels), np.mean((scores <= t) != labels))
        for t in thresholds
    )
    return {"auc": float(auc), "best_threshold_error": float(best_error)}
