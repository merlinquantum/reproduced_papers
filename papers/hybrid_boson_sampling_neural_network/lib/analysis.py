"""Kernel-separation and feature-adaptation diagnostics (Fig. 7, Table II)."""

from __future__ import annotations

import numpy as np
from sklearn.feature_selection import mutual_info_classif
from sklearn.linear_model import Ridge
from sklearn.metrics import accuracy_score
from sklearn.svm import SVC

HISTOGRAM_EDGES = np.linspace(0.0, 1.0, 21)  # bin width 0.05 on [0, 1] (Fig. 7)


def class_pair_histograms(
    kernel: np.ndarray, row_labels: np.ndarray, column_labels: np.ndarray, square: bool
) -> dict:
    """Normalised histograms of same-class and different-class kernel values.

    Diagonal entries are excluded for square (same-set) matrices, as in Fig. 7.
    Values outside [0, 1] (possible with shot noise or Nystrom) are clipped.
    """
    same = row_labels[:, None] == column_labels[None, :]
    valid = np.ones_like(same, dtype=bool)
    if square:
        np.fill_diagonal(valid, False)
    values = np.clip(kernel, 0.0, 1.0)
    result = {}
    for name, mask in (("same", same & valid), ("different", ~same & valid)):
        counts, _ = np.histogram(values[mask], bins=HISTOGRAM_EDGES)
        total = counts.sum()
        result[name] = (counts / total).tolist() if total else [0.0] * len(counts)
        result[f"{name}_count"] = int(total)
    return result


def jensen_shannon(p: np.ndarray, q: np.ndarray) -> float:
    """Eq. 17 with natural logarithms (maximum ln 2)."""
    p, q = np.asarray(p, float), np.asarray(q, float)
    mixture = 0.5 * (p + q)

    def kl(a: np.ndarray, b: np.ndarray) -> float:
        support = a > 0
        return float(np.sum(a[support] * np.log(a[support] / b[support])))

    return 0.5 * kl(p, mixture) + 0.5 * kl(q, mixture)


def chernoff_information(p: np.ndarray, q: np.ndarray, grid: int = 1001) -> float:
    """``C = -ln min_{s in [0,1]} sum_k p_k^s q_k^(1-s)`` on a uniform grid of ``s``."""
    p, q = np.asarray(p, float), np.asarray(q, float)
    s_values = np.linspace(0.0, 1.0, grid)
    with np.errstate(divide="ignore", invalid="ignore"):
        sums = [
            np.sum(np.where((p > 0) & (q > 0), p**s * q ** (1 - s), 0.0))
            if 0 < s < 1
            else np.sum(q if s == 0 else p)
            for s in s_values
        ]
    return float(-np.log(min(sums)))


def chernoff_readout_estimate(chernoff: float, epsilon: float = 0.1) -> float:
    """``N_readout ~ ln(1/epsilon) / C`` (p. 9)."""
    return float(np.log(1.0 / epsilon) / chernoff) if chernoff > 0 else float("inf")


def separation_summary(histograms: dict) -> dict:
    """JSD, Chernoff information and the Chernoff readout estimate of one histogram pair."""
    jsd = jensen_shannon(histograms["same"], histograms["different"])
    chernoff = chernoff_information(histograms["same"], histograms["different"])
    return {
        "jsd": jsd,
        "chernoff": chernoff,
        "n_readout_eps0.1": chernoff_readout_estimate(chernoff),
    }


def feature_adaptation_diagnostics(
    x_train: np.ndarray,
    x_test: np.ndarray,
    embedding_train: np.ndarray,
    embedding_test: np.ndarray,
    y_train: np.ndarray,
    y_test: np.ndarray,
    seed: int,
) -> dict:
    """Table II: mutual information, ridge reconstruction error, linear separability.

    Assumptions (LOG.md): MI per feature with ``mutual_info_classif`` (kNN
    estimator) on the training split; Eq. 30 ridge with alpha = 1 fitted on the
    training split and Eq. 31 evaluated on the test split; the linear SVM uses the
    paper's linear-kernel baseline settings.
    """
    mi_raw = mutual_info_classif(x_train, y_train, random_state=seed)
    mi_embedded = mutual_info_classif(embedding_train, y_train, random_state=seed)
    ridge = Ridge(alpha=1.0).fit(embedding_train, x_train)
    reconstruction = ridge.predict(embedding_test)
    mse = float(np.mean((x_test - reconstruction) ** 2))

    def linear_svm_accuracy(train: np.ndarray, test: np.ndarray) -> float:
        classifier = SVC(kernel="linear", degree=3, coef0=1, gamma="scale")
        classifier.fit(train, y_train)
        return float(accuracy_score(y_test, classifier.predict(test)))

    return {
        "mi_mean_raw": float(np.mean(mi_raw)),
        "mi_mean_embedded": float(np.mean(mi_embedded)),
        "mse_reconstruction": mse,
        "linear_svm_raw": linear_svm_accuracy(x_train, x_test),
        "linear_svm_embedded": linear_svm_accuracy(embedding_train, embedding_test),
    }


__all__ = [
    "HISTOGRAM_EDGES",
    "chernoff_information",
    "chernoff_readout_estimate",
    "class_pair_histograms",
    "feature_adaptation_diagnostics",
    "jensen_shannon",
    "separation_summary",
]
