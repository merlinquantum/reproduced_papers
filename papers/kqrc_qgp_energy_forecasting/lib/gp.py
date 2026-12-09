"""Gaussian-process regression: independent outputs with a shared kernel (Eqs. 14-16), and
the linear-model-of-coregionalization (LMC) multi-output baseline (Sec. IV).

Independent-output GP (QGP and the classical shared-kernel control B2):

    mu_* = K_*X (K_XX + s^2 I)^-1 Y,   Sigma_* = K_** - K_*X (K_XX + s^2 I)^-1 K_X*,
    log p(Y|X) = -1/2 sum_d y_d^T (K + s^2 I)^-1 y_d - D/2 log det(K + s^2 I) - ND/2 log 2pi,

with every hyperparameter fitted by Adam on the negative log marginal likelihood
(autograd; LOG.md "Gradient method").

LMC GP (the paper's classical multi-output baseline B1): K((x,d),(x',d')) = B[d,d'] k(x,x'),
B = W W^T + diag(kappa) with rank-Q W, an RBF k, and a shared noise; fitted the same way.
"""

from __future__ import annotations

import logging
import math

import numpy as np
import torch

logger = logging.getLogger(__name__)

CLASSICAL_KERNELS = ("rbf", "matern52", "rq")


def _sq_dist(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    return torch.clamp(
        (A**2).sum(1)[:, None] + (B**2).sum(1)[None, :] - 2.0 * A @ B.T, min=0.0
    )


def classical_kernel(
    name: str, A: torch.Tensor, B: torch.Tensor, params: dict
) -> torch.Tensor:
    """Isotropic stationary kernels with amplitude, used by the classical GP baselines."""
    ell = torch.exp(params["log_lengthscale"])
    amp = torch.exp(params["log_amplitude"])
    r2 = _sq_dist(A, B) / ell**2
    if name == "rbf":
        k = torch.exp(-0.5 * r2)
    elif name == "matern52":
        r = torch.sqrt(r2 + 1e-12)
        k = (1 + math.sqrt(5) * r + 5.0 / 3.0 * r2) * torch.exp(-math.sqrt(5) * r)
    elif name == "rq":
        alpha = torch.exp(params["log_alpha"])
        k = (1 + r2 / (2 * alpha)) ** (-alpha)
    else:
        raise ValueError(f"unknown kernel {name!r}; choose from {CLASSICAL_KERNELS}")
    return amp * k


def negative_log_likelihood(
    K: torch.Tensor, Y: torch.Tensor, noise: torch.Tensor
) -> torch.Tensor:
    """Joint NLL of D independent outputs sharing the kernel (Eq. 16, negated)."""
    N, D = Y.shape
    A = K + (noise + 1e-8) * torch.eye(N, dtype=K.dtype, device=K.device)
    L = torch.linalg.cholesky(A)
    alpha = torch.cholesky_solve(Y, L)
    return (
        0.5 * (Y * alpha).sum()
        + D * torch.log(torch.diagonal(L)).sum()
        + 0.5 * N * D * math.log(2 * math.pi)
    )


def predict(
    K_xx: torch.Tensor,
    K_sx: torch.Tensor,
    k_ss: torch.Tensor,
    Y: torch.Tensor,
    noise: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Predictive mean (N*, D) and shared latent variance (N*,) (Eqs. 14-15)."""
    N = K_xx.shape[0]
    A = K_xx + (noise + 1e-8) * torch.eye(N, dtype=K_xx.dtype, device=K_xx.device)
    L = torch.linalg.cholesky(A)
    mean = K_sx @ torch.cholesky_solve(Y, L)
    v = torch.cholesky_solve(K_sx.T, L)
    var = k_ss - (K_sx * v.T).sum(1)
    return mean, torch.clamp(var, min=0.0)


def fit_hyperparameters(
    loss_fn, params: dict, iterations: int, lr: float, label: str
) -> list[float]:
    """Adam on the NLL; logs one TRAIN_STEP_COMPLETED line per 10 iterations and at the end."""
    optimizer = torch.optim.Adam(list(params.values()), lr=lr)
    history = []
    for step in range(1, iterations + 1):
        optimizer.zero_grad()
        loss = loss_fn()
        loss.backward()
        optimizer.step()
        history.append(float(loss.detach()))
        if step % 10 == 0 or step == iterations:
            logger.debug(
                "%s | iter %d/%d | nll=%.6f", label, step, iterations, history[-1]
            )
    logger.info(
        "TRAIN_STEP_COMPLETED | %s | iterations=%d | final_nll=%.6f",
        label,
        iterations,
        history[-1],
    )
    return history


def fit_classical_gp(
    name: str,
    X: torch.Tensor,
    Y: torch.Tensor,
    iterations: int,
    lr: float,
    restarts: int,
    generator: torch.Generator,
    label: str,
) -> dict:
    """Independent-output GP with a shared classical kernel, best of ``restarts`` fits."""
    median = (
        torch.sqrt(torch.median(_sq_dist(X, X)[_sq_dist(X, X) > 0])).item()
        if len(X) > 1
        else 1.0
    )
    best = None
    for restart in range(restarts):
        scale = float(
            torch.exp(torch.empty(1).uniform_(-1.0, 1.0, generator=generator))
        )
        params = {
            "log_lengthscale": torch.tensor(
                math.log(max(median, 1e-3) * scale), dtype=X.dtype, requires_grad=True
            ),
            "log_amplitude": torch.tensor(0.0, dtype=X.dtype, requires_grad=True),
            "log_noise": torch.tensor(math.log(0.1), dtype=X.dtype, requires_grad=True),
        }
        if name == "rq":
            params["log_alpha"] = torch.tensor(0.0, dtype=X.dtype, requires_grad=True)

        def loss(params=params):
            return negative_log_likelihood(
                classical_kernel(name, X, X, params), Y, torch.exp(params["log_noise"])
            )

        history = fit_hyperparameters(
            loss, params, iterations, lr, f"{label} | restart={restart}"
        )
        if best is None or history[-1] < best["nll"]:
            best = {
                "params": {k: v.detach().clone() for k, v in params.items()},
                "nll": history[-1],
                "history": history,
            }
    return best


def predict_classical_gp(
    name: str, fit: dict, X: torch.Tensor, Y: torch.Tensor, Xs: torch.Tensor
):
    """Predictive mean and variance of a fitted classical GP."""
    p = fit["params"]
    K = classical_kernel(name, X, X, p)
    Ks = classical_kernel(name, Xs, X, p)
    kss = torch.exp(p["log_amplitude"]) * torch.ones(
        len(Xs), dtype=X.dtype, device=X.device
    )
    return predict(K, Ks, kss, Y, torch.exp(p["log_noise"]))


def _lmc_full(B: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    # Ordering of vec(Y): output-major (all points of output 0, then output 1, ...).
    return torch.kron(B, k)


def fit_lmc_gp(
    X: torch.Tensor,
    Y: torch.Tensor,
    rank: int,
    iterations: int,
    lr: float,
    restarts: int,
    generator: torch.Generator,
    label: str,
) -> dict:
    """LMC multi-output GP (RBF base kernel), best of ``restarts`` fits."""
    N, D = Y.shape
    y = Y.T.reshape(-1, 1)
    median = torch.sqrt(torch.median(_sq_dist(X, X)[_sq_dist(X, X) > 0])).item()
    best = None
    for restart in range(restarts):
        scale = float(
            torch.exp(torch.empty(1).uniform_(-1.0, 1.0, generator=generator))
        )
        params = {
            "log_lengthscale": torch.tensor(
                math.log(max(median, 1e-3) * scale), dtype=X.dtype, requires_grad=True
            ),
            "W": (
                0.5 * torch.randn(D, rank, generator=generator, dtype=X.dtype)
            ).requires_grad_(True),
            "log_kappa": torch.full(
                (D,), math.log(0.1), dtype=X.dtype, requires_grad=True
            ),
            "log_noise": torch.tensor(math.log(0.1), dtype=X.dtype, requires_grad=True),
        }

        def coreg(params=params):
            return params["W"] @ params["W"].T + torch.diag(
                torch.exp(params["log_kappa"])
            )

        def loss(params=params, coreg=coreg):
            k = torch.exp(
                -0.5 * _sq_dist(X, X) / torch.exp(params["log_lengthscale"]) ** 2
            )
            return negative_log_likelihood(
                _lmc_full(coreg(), k), y, torch.exp(params["log_noise"])
            )

        history = fit_hyperparameters(
            loss, params, iterations, lr, f"{label} | restart={restart}"
        )
        if best is None or history[-1] < best["nll"]:
            with torch.no_grad():
                best = {
                    "params": {k: v.detach().clone() for k, v in params.items()},
                    "B": coreg().detach().clone(),
                    "nll": history[-1],
                    "history": history,
                }
    return best


def predict_lmc_gp(fit: dict, X: torch.Tensor, Y: torch.Tensor, Xs: torch.Tensor):
    """Predictive mean (N*, D) and per-output variance (N*, D) of a fitted LMC GP."""
    p, B = fit["params"], fit["B"]
    N, D = Y.shape
    ell2 = torch.exp(p["log_lengthscale"]) ** 2
    k = torch.exp(-0.5 * _sq_dist(X, X) / ell2)
    ks = torch.exp(-0.5 * _sq_dist(Xs, X) / ell2)
    A = _lmc_full(B, k) + (torch.exp(p["log_noise"]) + 1e-8) * torch.eye(
        N * D, dtype=X.dtype
    )
    L = torch.linalg.cholesky(A)
    Ks = _lmc_full(B, ks)  # (D*N*, D*N)
    mean = (Ks @ torch.cholesky_solve(Y.T.reshape(-1, 1), L)).reshape(D, len(Xs)).T
    v = torch.cholesky_solve(Ks.T, L)
    var = (torch.diag(B)[:, None] * torch.ones(D, len(Xs), dtype=X.dtype)).reshape(
        -1
    ) - (Ks * v.T).sum(1)
    return mean, torch.clamp(var.reshape(D, len(Xs)).T, min=0.0)


def to_numpy(t: torch.Tensor) -> np.ndarray:
    return t.detach().cpu().numpy()
