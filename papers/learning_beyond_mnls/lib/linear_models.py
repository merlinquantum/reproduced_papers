"""Classical linear models on a fixed feature map (paper Secs. II-III, Apps. B-C).

* MNLS: beta_MNLS = Phi^+ y = Phi^T (Phi Phi^T)^-1 y (overparameterised regime).
* Iterative fits of the least-squares loss 1/2 ||Phi beta - y||^2 from beta_0:
  gradient descent, heavy-ball momentum (both covered by Thm. 7) and Adam (not
  covered; the paper leaves it open).
* Kernel ridge regression with the linear kernel K = Phi Phi^T (lambda = 0 is
  the MNLS limit).
* Random-feature (RF) regression (Thm. 1): sample D frequencies from q over
  Omega with importance weights 1 / (D q_j).
* Cross-validated baselines for E11: ridge on the feature map, and an RBF
  kernel ridge regression that is not restricted to the feature map.
"""

from __future__ import annotations

import logging

import numpy as np

logger = logging.getLogger(__name__)


def mnls_weights(Phi: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Minimum-norm least-squares weights Phi^+ y (SVD-based ``lstsq``)."""
    return np.linalg.lstsq(Phi, y, rcond=None)[0]


def row_space_basis(Phi: np.ndarray) -> np.ndarray:
    """Orthonormal basis of the row space of Phi, shape ``(n_features, rank)``."""
    u, singular_values, vt = np.linalg.svd(Phi, full_matrices=False)
    rank = int(
        np.sum(
            singular_values > singular_values[0] * max(Phi.shape) * np.finfo(float).eps
        )
    )
    return vt[:rank].T


def weight_diagnostics(
    beta: np.ndarray, beta_mnls: np.ndarray, row_basis: np.ndarray
) -> dict:
    """Distance and norm diagnostics of beta relative to beta_MNLS.

    ``row_space_fraction`` is ||P_row beta||^2 / ||beta||^2; ``null_norm`` is the
    norm of the component orthogonal to the row space (the u of Eq. E37).
    """
    projection = row_basis @ (row_basis.T @ beta)
    norm = float(np.linalg.norm(beta))
    mnls_norm = float(np.linalg.norm(beta_mnls))
    return {
        "norm": norm,
        "mnls_norm": mnls_norm,
        "norm_ratio": norm / mnls_norm,
        "rel_distance": float(np.linalg.norm(beta - beta_mnls)) / mnls_norm,
        "row_space_fraction": float(np.dot(projection, projection)) / norm**2
        if norm > 0
        else float("nan"),
        "null_norm": float(np.linalg.norm(beta - projection)),
    }


def iterative_least_squares(
    Phi: np.ndarray,
    y: np.ndarray,
    method: str,
    lr: float,
    max_steps: int,
    tol: float,
    beta0: np.ndarray,
    momentum: float = 0.9,
    adam_betas: tuple[float, float] = (0.9, 0.999),
    adam_eps: float = 1e-8,
    checkpoint_every: int = 1000,
    beta_reference: np.ndarray | None = None,
    label: str = "",
) -> dict:
    """Minimise 1/2 ||Phi beta - y||^2 with GD, heavy-ball momentum or Adam.

    Parameters
    ----------
    Phi, y : numpy.ndarray
        Features ``(M, n_features)`` and labels ``(M,)``.
    method : str
        ``"gd"``, ``"momentum"`` or ``"adam"``.
    lr : float
        Step size.
    max_steps : int
        Iteration cap.
    tol : float
        Stop when ||beta_{k+1} - beta_k|| <= tol ||beta_k|| (relative change).
    beta0 : numpy.ndarray
        Initial weights (Thm. 7 assumes 0).
    momentum : float
        Heavy-ball coefficient. Default value is 0.9.
    adam_betas : tuple of float
        Adam moment decay rates. Default value is (0.9, 0.999).
    adam_eps : float
        Adam denominator offset. Default value is 1e-8.
    checkpoint_every : int
        Log and record a checkpoint every this many steps. Default value is 1000.
    beta_reference : numpy.ndarray | None
        If given, checkpoints record ||beta - beta_reference||. Default value is None.
    label : str
        Prefix for log lines. Default value is "".

    Returns
    -------
    dict
        ``beta``, ``steps``, ``converged``, ``train_mse`` and ``history`` (list of
        checkpoint dicts).
    """
    beta = beta0.astype(np.float64).copy()
    velocity = np.zeros_like(beta)
    first_moment = np.zeros_like(beta)
    second_moment = np.zeros_like(beta)
    history = []
    converged = False
    step = 0
    for step in range(1, max_steps + 1):
        residual = Phi @ beta - y
        gradient = Phi.T @ residual
        if method == "gd":
            update = -lr * gradient
        elif method == "momentum":
            velocity = momentum * velocity - lr * gradient
            update = velocity
        elif method == "adam":
            first_moment = adam_betas[0] * first_moment + (1 - adam_betas[0]) * gradient
            second_moment = (
                adam_betas[1] * second_moment + (1 - adam_betas[1]) * gradient**2
            )
            m_hat = first_moment / (1 - adam_betas[0] ** step)
            v_hat = second_moment / (1 - adam_betas[1] ** step)
            update = -lr * m_hat / (np.sqrt(v_hat) + adam_eps)
        else:
            raise ValueError(f"Unknown method {method!r}")
        beta = beta + update
        change = np.linalg.norm(update)
        scale = max(np.linalg.norm(beta), np.finfo(float).tiny)
        converged = change <= tol * scale
        if step % checkpoint_every == 0 or converged or step == max_steps:
            mse = float(np.mean((Phi @ beta - y) ** 2))
            record = {
                "step": step,
                "train_mse": mse,
                "rel_change": float(change / scale),
            }
            if beta_reference is not None:
                record["distance_to_reference"] = float(
                    np.linalg.norm(beta - beta_reference)
                )
            history.append(record)
            logger.info(
                "TRAIN_STEP_COMPLETED | %s | method=%s | step=%d/%d | train_mse=%.3e | rel_change=%.3e%s",
                label,
                method,
                step,
                max_steps,
                mse,
                record["rel_change"],
                f" | dist_ref={record['distance_to_reference']:.3e}"
                if beta_reference is not None
                else "",
            )
        if converged:
            break
    return {
        "beta": beta,
        "steps": step,
        "converged": bool(converged),
        "train_mse": float(np.mean((Phi @ beta - y) ** 2)),
        "history": history,
    }


def kernel_ridge_weights(Phi: np.ndarray, y: np.ndarray, ridge: float) -> np.ndarray:
    """Primal weights of linear-kernel ridge regression, beta = Phi^T (K + ridge I)^-1 y.

    ``ridge = 0`` gives the interpolating KRR solution; it requires K to be
    invertible and fails clearly otherwise.
    """
    K = Phi @ Phi.T
    alpha = np.linalg.solve(K + ridge * np.eye(K.shape[0]), y)
    return Phi.T @ alpha


def rf_sampling_distribution(
    n_frequencies: int, mode: str, beta_mnls: np.ndarray | None, include_constant: bool
) -> np.ndarray:
    """Sampling distribution q over frequencies for RF regression.

    ``"uniform"``: q_j = 1/p. ``"importance"``: q_j proportional to
    |beta_cos,j| + |beta_sin,j| of beta_MNLS (LOG.md, S1 RF features).
    """
    if mode == "uniform":
        return np.full(n_frequencies, 1.0 / n_frequencies)
    if mode == "importance":
        if beta_mnls is None:
            raise ValueError("importance sampling needs beta_mnls")
        core = beta_mnls[1:] if include_constant else beta_mnls
        weights = np.abs(core[:n_frequencies]) + np.abs(core[n_frequencies:])
        return weights / weights.sum()
    raise ValueError(f"Unknown RF sampling mode {mode!r}")


def rf_feature_weights(rng: np.random.Generator, q: np.ndarray, D: int) -> np.ndarray:
    """Per-frequency weights w_j = count_j / (D q_j) for D draws from q.

    The RF features of Thm. 1 are psi_i(x) = phi_{j_i}(x) / sqrt(D q_{j_i}); since
    cos a cos b + sin a sin b only depends on the frequency, the RF kernel is
    K_RF(x, x') = sum_j w_j k_j(x, x'), i.e. Phi diag(w) Phi^T. This keeps memory
    O(p) for any D.
    """
    counts = np.bincount(
        rng.choice(q.size, size=D, replace=True, p=q), minlength=q.size
    )
    weights = np.zeros(q.size)
    sampled = counts > 0
    weights[sampled] = counts[sampled] / (D * q[sampled])
    return weights


def rf_regression_weights(
    Phi: np.ndarray,
    y: np.ndarray,
    frequency_weights: np.ndarray,
    include_constant: bool,
) -> np.ndarray:
    """Minimum-norm RF regression expressed in the original feature basis.

    With feature scaling s = sqrt(w) per cos/sin pair, the RF model is the
    min-norm interpolant on Phi diag(s); in the original basis its weights are
    beta_RF = diag(w) Phi^T K_RF^+ y. The constant feature, when present, is
    always kept (weight 1).
    """
    column_weights = np.concatenate([frequency_weights, frequency_weights])
    if include_constant:
        column_weights = np.concatenate([[1.0], column_weights])
    K_rf = (Phi * column_weights[None, :]) @ Phi.T
    alpha = np.linalg.lstsq(K_rf, y, rcond=None)[0]
    return column_weights * (Phi.T @ alpha)


def fold_indices(rng: np.random.Generator, M: int, folds: int) -> list[np.ndarray]:
    """Random partition of range(M) into ``folds`` held-out index sets."""
    order = rng.permutation(M)
    return np.array_split(order, folds)


def kernel_ridge_cv(
    K: np.ndarray, y: np.ndarray, ridges, splits: list[np.ndarray]
) -> dict:
    """Choose a ridge parameter by k-fold CV on training data only.

    Parameters
    ----------
    K : numpy.ndarray
        Training kernel matrix ``(M, M)``.
    y : numpy.ndarray
        Training labels.
    ridges : sequence of float
        Candidate ridge values (0 allowed; solved with ``lstsq``).
    splits : list of numpy.ndarray
        Held-out index sets from :func:`fold_indices`.

    Returns
    -------
    dict
        ``ridge`` (selected), ``cv_mse`` per candidate.
    """
    scores = []
    for ridge in ridges:
        errors = []
        for held_out in splits:
            train = np.setdiff1d(np.arange(K.shape[0]), held_out)
            system = K[np.ix_(train, train)] + ridge * np.eye(train.size)
            alpha = np.linalg.lstsq(system, y[train], rcond=None)[0]
            prediction = K[np.ix_(held_out, train)] @ alpha
            errors.append(np.mean((prediction - y[held_out]) ** 2))
        scores.append(float(np.mean(errors)))
    best = int(np.argmin(scores))
    return {
        "ridge": float(ridges[best]),
        "cv_mse": dict(zip(map(float, ridges), scores)),
    }


def rbf_kernel(X1: np.ndarray, X2: np.ndarray, gamma: float) -> np.ndarray:
    """Gaussian (RBF) kernel exp(-gamma ||x - x'||^2) on raw inputs.

    It uses the Euclidean distance of x in [0, 2 pi)^d, i.e. it is not told
    that the target is periodic: a classical model outside the feature map.
    """
    squared = (
        np.sum(X1**2, axis=1)[:, None] + np.sum(X2**2, axis=1)[None, :] - 2 * X1 @ X2.T
    )
    return np.exp(-gamma * np.maximum(squared, 0.0))


def rbf_krr_cv(
    X: np.ndarray, y: np.ndarray, gammas, ridges, splits: list[np.ndarray]
) -> dict:
    """RBF kernel ridge regression with (gamma, ridge) chosen by k-fold CV on training data.

    All candidates use the same folds.

    Returns
    -------
    dict
        ``gamma``, ``ridge``, ``alpha`` (dual weights on X) and ``cv_mse`` table.
    """
    best = None
    table = {}
    for gamma in gammas:
        K = rbf_kernel(X, X, gamma)
        result = kernel_ridge_cv(K, y, ridges, splits)
        for ridge, score in result["cv_mse"].items():
            table[f"gamma={gamma:g},ridge={ridge:g}"] = score
            if best is None or score < best[0]:
                best = (score, gamma, ridge)
    _, gamma, ridge = best
    K = rbf_kernel(X, X, gamma)
    alpha = np.linalg.lstsq(K + ridge * np.eye(K.shape[0]), y, rcond=None)[0]
    return {
        "gamma": float(gamma),
        "ridge": float(ridge),
        "alpha": alpha,
        "cv_mse": table,
    }
