"""Kernel machines on precomputed Gram matrices (paper Sec. 3.3, App. A.2).

sQUlearn's QKRR, QSVR and QSVC are the classical algorithms applied to a
quantum Gram matrix; these wrappers do the same with scikit-learn / SciPy.
"""

from __future__ import annotations

import warnings

import numpy as np
import scipy.linalg
from sklearn.exceptions import ConvergenceWarning
from sklearn.svm import SVC, SVR

METHODS_BY_TASK = {
    "regression": ("KRR", "SVR"),
    "classification": ("SVC",),
}


class GramMatrixNotPositiveDefiniteError(ValueError):
    """Raised when ``K + alpha I`` has no Cholesky factorization."""


class PrecomputedKernelRidge:
    """Kernel ridge regression on a precomputed Gram matrix (paper Eq. A6).

    Solves ``(K + alpha I) c = y`` with a Cholesky factorization, as
    sQUlearn's ``QKRR`` does.

    Parameters
    ----------
    alpha : float
        Tikhonov regularization strength (``lambda`` in the paper).
    """

    def __init__(self, alpha: float):
        self.alpha = alpha
        self.dual_coefficients_: np.ndarray | None = None

    def fit(self, gram_train: np.ndarray, targets: np.ndarray):
        """Fit the dual coefficients.

        Parameters
        ----------
        gram_train : numpy.ndarray
            Training Gram matrix, shape ``(n, n)``.
        targets : numpy.ndarray
            Training targets, shape ``(n,)``.

        Returns
        -------
        PrecomputedKernelRidge
            The fitted estimator.

        Raises
        ------
        GramMatrixNotPositiveDefiniteError
            If the regularized Gram matrix is not positive definite.
        """
        regularized = gram_train + self.alpha * np.eye(gram_train.shape[0])
        try:
            factor = scipy.linalg.cholesky(regularized, lower=True)
        except np.linalg.LinAlgError as error:
            # sQUlearn only prints "Increase regularization parameter alpha"
            # here and leaves the model unfitted; callers treat it as a failed
            # hyperparameter trial.
            raise GramMatrixNotPositiveDefiniteError(str(error)) from error
        self.dual_coefficients_ = scipy.linalg.cho_solve((factor, True), targets)
        return self

    def predict(self, gram_eval_train: np.ndarray) -> np.ndarray:
        """Predict from the Gram matrix between evaluation and training points."""
        return gram_eval_train @ self.dual_coefficients_


def build_estimator(
    method: str, parameters: dict, max_iterations: dict[str, int], svc_seed: int
):
    """Create an unfitted kernel machine.

    Parameters
    ----------
    method : str
        "KRR", "SVR" or "SVC".
    parameters : dict
        Method hyperparameters: ``alpha`` (KRR); ``C`` and ``epsilon`` (SVR);
        ``C`` (SVC).
    max_iterations : dict
        libsvm iteration caps, keys "SVR" and "SVC" (-1 for no cap).
    svc_seed : int
        ``random_state`` of the SVC.

    Returns
    -------
    object
        Estimator with ``fit(gram_train, targets)``.
    """
    if method == "KRR":
        return PrecomputedKernelRidge(alpha=parameters["alpha"])
    if method == "SVR":
        return SVR(
            kernel="precomputed",
            C=parameters["C"],
            epsilon=parameters["epsilon"],
            max_iter=max_iterations["SVR"],
        )
    if method == "SVC":
        return SVC(
            kernel="precomputed",
            C=parameters["C"],
            max_iter=max_iterations["SVC"],
            random_state=svc_seed,
        )
    raise ValueError(f"Unknown kernel method '{method}'.")


def fit_estimator(estimator, gram_train: np.ndarray, targets: np.ndarray) -> bool:
    """Fit an estimator and report whether libsvm hit its iteration cap.

    Parameters
    ----------
    estimator : object
        Output of :func:`build_estimator`.
    gram_train : numpy.ndarray
        Training Gram matrix.
    targets : numpy.ndarray
        Training targets.

    Returns
    -------
    bool
        True if a ``ConvergenceWarning`` was raised during the fit.
    """
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", category=ConvergenceWarning)
        estimator.fit(gram_train, targets)
    return any(issubclass(w.category, ConvergenceWarning) for w in caught)


def decision_scores(estimator, method: str, gram_eval_train: np.ndarray) -> np.ndarray:
    """Return regression predictions or classification decision values."""
    if method == "SVC":
        return estimator.decision_function(gram_eval_train)
    return estimator.predict(gram_eval_train)
