"""Tests for the classical linear models and analysis helpers."""

from __future__ import annotations

import numpy as np
import pytest
from common import PROJECT_DIR  # noqa: F401
from learning_beyond_mnls.lib import analysis, data, linear_models

CFG = {
    "d": 1,
    "p": 30,
    "M": 10,
    "n_test": 0,
    "target": "dense",
    "include_constant": False,
}


@pytest.fixture(scope="module")
def dataset():
    return data.generate_fourier_dataset(CFG, 11, ("lm", 0))


def test_mnls_interpolates_and_lies_in_row_space(dataset):
    Phi, y = dataset["Phi_train"], dataset["y_train"]
    beta = linear_models.mnls_weights(Phi, y)
    assert np.max(np.abs(Phi @ beta - y)) < 1e-10
    explicit = Phi.T @ np.linalg.solve(Phi @ Phi.T, y)
    assert np.allclose(beta, explicit, atol=1e-10)
    diag = linear_models.weight_diagnostics(
        beta, beta, linear_models.row_space_basis(Phi)
    )
    assert abs(diag["row_space_fraction"] - 1) < 1e-10 and diag["rel_distance"] == 0


@pytest.mark.parametrize("method", ["gd", "momentum"])
def test_gd_and_momentum_converge_to_mnls(dataset, method):
    Phi, y = dataset["Phi_train"], dataset["y_train"]
    beta_mnls = linear_models.mnls_weights(Phi, y)
    lam_max = np.linalg.eigvalsh(Phi @ Phi.T)[-1]
    fit = linear_models.iterative_least_squares(
        Phi,
        y,
        method,
        1.0 / lam_max,
        200000,
        1e-13,
        np.zeros(Phi.shape[1]),
        checkpoint_every=50000,
        beta_reference=beta_mnls,
    )
    assert fit["converged"]
    assert np.linalg.norm(fit["beta"] - beta_mnls) / np.linalg.norm(beta_mnls) < 1e-8


def test_adam_runs_and_reduces_loss(dataset):
    Phi, y = dataset["Phi_train"], dataset["y_train"]
    fit = linear_models.iterative_least_squares(
        Phi, y, "adam", 1e-2, 3000, 1e-14, np.zeros(Phi.shape[1]), checkpoint_every=1000
    )
    assert fit["train_mse"] < 1e-2 * np.mean(y**2)


def test_krr_ridge_zero_equals_mnls(dataset):
    Phi, y = dataset["Phi_train"], dataset["y_train"]
    assert np.allclose(
        linear_models.kernel_ridge_weights(Phi, y, 0.0),
        linear_models.mnls_weights(Phi, y),
        atol=1e-9,
    )


def test_rf_weights_unbiased_and_converge(dataset):
    Phi, y = dataset["Phi_train"], dataset["y_train"]
    p = CFG["p"]
    q = linear_models.rf_sampling_distribution(p, "uniform", None, False)
    rng = np.random.default_rng(0)
    mean_weights = np.mean(
        [linear_models.rf_feature_weights(rng, q, 50) for _ in range(4000)], axis=0
    )
    assert np.allclose(mean_weights, 1.0, atol=0.05)
    beta_mnls = linear_models.mnls_weights(Phi, y)
    errors = []
    for D in (100, 100000):
        w = linear_models.rf_feature_weights(np.random.default_rng(1), q, D)
        errors.append(
            np.linalg.norm(
                linear_models.rf_regression_weights(Phi, y, w, False) - beta_mnls
            )
        )
    assert errors[1] < errors[0] and errors[1] < 0.25 * np.linalg.norm(beta_mnls)


def test_importance_distribution_sums_to_one(dataset):
    beta = linear_models.mnls_weights(dataset["Phi_train"], dataset["y_train"])
    q = linear_models.rf_sampling_distribution(CFG["p"], "importance", beta, False)
    assert np.isclose(q.sum(), 1.0) and np.all(q >= 0)


def test_cv_selects_from_grid(dataset):
    Phi, y = dataset["Phi_train"], dataset["y_train"]
    splits = linear_models.fold_indices(np.random.default_rng(0), Phi.shape[0], 5)
    result = linear_models.kernel_ridge_cv(Phi @ Phi.T, y, [0.0, 1e-3, 1e-1], splits)
    assert result["ridge"] in (0.0, 1e-3, 1e-1) and len(result["cv_mse"]) == 3
    rbf = linear_models.rbf_krr_cv(
        dataset["X_train"], y, [1.0, 10.0], [1e-6, 1e-2], splits
    )
    assert rbf["alpha"].shape == (Phi.shape[0],)


@pytest.mark.parametrize("d,L,include_constant", [(1, 5, False), (2, 3, True)])
def test_fft_grid_matches_direct_evaluation(d, L, include_constant):
    omegas = data.integer_spectrum(d, L=L)
    rng = np.random.default_rng(3)
    beta = rng.normal(size=data.feature_dimension(omegas.shape[0], include_constant))
    G = 16
    grid = analysis.fourier_grid_values(omegas, beta, include_constant, G)
    index = rng.integers(0, G, size=(10, d))
    X = index * 2 * np.pi / G
    direct = analysis.fourier_values(X, omegas, beta, include_constant)
    assert np.allclose(grid[tuple(index.T)], direct, atol=1e-10)
    Phi = data.fourier_features(X, omegas, include_constant)
    assert np.allclose(Phi @ beta, direct, atol=1e-10)


def test_sup_estimate_is_at_least_grid_max():
    omegas = data.integer_spectrum(1, p=10)
    beta = np.random.default_rng(4).normal(size=20)
    sup = analysis.estimate_sup_abs(omegas, beta, False, 64, 3)
    assert sup["refined_max"] >= sup["grid_max"] and sup["is_lower_bound"]
    dense = np.abs(
        analysis.fourier_values(
            np.linspace(0, 2 * np.pi, 200001)[:, None], omegas, beta, False
        )
    ).max()
    assert sup["refined_max"] >= dense - 1e-6


def test_statistics_helpers():
    ci = analysis.mean_ci([1.0, 2.0, 3.0])
    assert ci["ci_low"] < 2.0 < ci["ci_high"]
    fit = analysis.loglog_slope([1, 10, 100, 1000], [1, 10**-0.5, 10**-1, 10**-1.5])
    assert np.isclose(fit["slope"], -0.5)
