"""QGP feature map, projected kernel, GP likelihood and LMC; readout LOO."""

from __future__ import annotations

import math

import common  # noqa: F401
import numpy as np
import pytest
import torch
from kqrc_qgp_energy_forecasting.lib import gp, qgp, readout
from scipy.stats import multivariate_normal


def test_mps_matches_statevector_pair_states():
    X = np.random.default_rng(0).uniform(0, np.pi, size=(3, 6))
    sv = qgp.statevector_pair_rdms(X, qgp.adjacent_pairs(6))
    mps = qgp.mps_adjacent_rdms(X)
    assert np.allclose(sv, mps, atol=1e-10)


def test_pair_states_are_density_matrices():
    rdms = qgp.statevector_pair_rdms(
        np.random.default_rng(1).uniform(0, np.pi, (2, 5)), qgp.all_pairs(5)
    )
    for rho in rdms.reshape(-1, 4, 4):
        assert np.isclose(np.trace(rho).real, 1.0)
        assert np.allclose(rho, rho.conj().T)
        assert np.linalg.eigvalsh(rho).min() > -1e-12


def test_mps_scales_to_100_qubits_with_small_bond_dimension():
    x = np.random.default_rng(2).uniform(0, np.pi, 100)
    mps = qgp.feature_mps(x)
    assert max(A.shape[2] for A in mps) <= 16
    rdms = qgp.mps_adjacent_rdms(x[None, :])
    assert np.allclose(np.trace(rdms[0], axis1=1, axis2=2).real, 1.0)


def test_projected_kernel_is_theta_invariant_and_bounded():
    X = np.random.default_rng(3).uniform(0, np.pi, (6, 5))
    rdms, pairs = qgp.pair_rdms(X, "adjacent", "statevector")
    rdms = torch.as_tensor(rdms)
    theta = torch.tensor(
        np.random.default_rng(4).uniform(0, 2 * np.pi, 5), requires_grad=True
    )
    rotated = qgp.rotate_rdms(rdms, theta, pairs)
    K = qgp.projected_kernel(rotated, rotated)
    K0 = qgp.projected_kernel(rdms, rdms)
    assert torch.allclose(K, K0, atol=1e-12)
    assert torch.all(K.diagonal() <= 1 + 1e-12)
    Y = torch.as_tensor(np.random.default_rng(5).normal(size=(6, 5)))
    nll = gp.negative_log_likelihood(K, Y, torch.tensor(0.1, dtype=torch.float64))
    (grad,) = torch.autograd.grad(nll, theta)
    assert grad.abs().max() < 1e-10


def test_nll_matches_scipy_multivariate_normal():
    rng = np.random.default_rng(6)
    A = rng.normal(size=(7, 7))
    K = torch.as_tensor(A @ A.T / 7)
    Y = torch.as_tensor(rng.normal(size=(7, 3)))
    noise = 0.2
    expected = -sum(
        multivariate_normal(np.zeros(7), K.numpy() + (noise + 1e-8) * np.eye(7)).logpdf(
            Y[:, d].numpy()
        )
        for d in range(3)
    )
    assert math.isclose(
        float(
            gp.negative_log_likelihood(K, Y, torch.tensor(noise, dtype=torch.float64))
        ),
        expected,
        rel_tol=1e-9,
    )


def test_predict_interpolates_noise_free_training_points():
    X = torch.linspace(0, 1, 6, dtype=torch.float64)[:, None]
    Y = torch.sin(3 * X)
    params = {
        "log_lengthscale": torch.tensor(math.log(0.3)),
        "log_amplitude": torch.tensor(0.0),
    }
    K = gp.classical_kernel("rbf", X, X, params)
    mean, var = gp.predict(
        K, K, K.diagonal(), Y, torch.tensor(1e-10, dtype=torch.float64)
    )
    assert torch.allclose(mean, Y, atol=1e-5) and torch.all(var < 1e-5)


def test_lmc_with_identity_coregionalization_equals_independent_gps():
    rng = np.random.default_rng(7)
    X = torch.as_tensor(rng.random((5, 2)))
    Y = torch.as_tensor(rng.normal(size=(5, 3)))
    k = torch.exp(-0.5 * gp._sq_dist(X, X) / 0.5**2)
    noise = torch.tensor(0.1, dtype=torch.float64)
    lmc = gp.negative_log_likelihood(
        gp._lmc_full(torch.eye(3, dtype=torch.float64), k), Y.T.reshape(-1, 1), noise
    )
    independent = gp.negative_log_likelihood(k, Y, noise)
    assert torch.allclose(lmc, independent)


@pytest.mark.parametrize("kernel", ["rbf", "linear"])
def test_closed_form_loo_matches_brute_force(kernel):
    rng = np.random.default_rng(8)
    X, y = rng.random((9, 3)), rng.normal(size=9)
    lam = 0.05
    K = readout.rbf_kernel(X, X, 2.0) if kernel == "rbf" else X @ X.T
    closed = readout._loo_errors(K, y, lam)
    brute = []
    for i in range(9):
        keep = np.arange(9) != i
        alpha = np.linalg.solve(K[np.ix_(keep, keep)] + lam * np.eye(8), y[keep])
        brute.append(y[i] - K[i, keep] @ alpha)
    assert np.allclose(closed, brute)


def test_direct_readout_uses_only_training_hours():
    rng = np.random.default_rng(9)
    feats = rng.random((40, 2))
    target = rng.random(40)
    grid = {"window_lengths": [1, 2], "gamma_factors": [1.0], "lambdas": [1e-2]}
    base = readout.fit_predict_direct(feats, target, 10, 24, 5, grid)
    changed = target.copy()
    changed[25:] = 99.0  # forecast hours must not influence the fit
    feats_changed = feats.copy()
    feats_changed[25:] = 99.0
    after = readout.fit_predict_direct(feats_changed, changed, 10, 24, 5, grid)
    assert np.allclose(base["predictions"], after["predictions"])
    stacked = readout.stack_window(np.arange(6.0)[:, None], 3)
    assert np.isnan(stacked[1]).all() and np.allclose(stacked[4], [2, 3, 4])
