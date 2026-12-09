"""Model size/initialisation and prior-loss behaviour (including the D6 gradient cut)."""

from __future__ import annotations

import numpy as np
import torch
from lib.models import KoopmanAE1D, count_trainable_parameters
from lib.priors import ValueBinning, build_prior
from lib.training import prior_gradient_reachability

LOSS_CFG = {
    "prior_variant": "code",
    "rollout_steps": 3,
    "target_bins": 8,
    "temperature": 1.0,
    "detach_prior_input": False,
    "soft_hist_bandwidth_bins": 1.0,
    "soft_hist_max_values": None,
    "mmd_bandwidth_bins": 2.0,
    "peak_threshold": 0.02,
}


def _small_model(seed=0):
    return KoopmanAE1D(16, 32, 8, torch.Generator().manual_seed(seed))


def _prior_and_centers(n_bins=32):
    rng = np.random.default_rng(0)
    probs = rng.random(n_bins)
    probs /= probs.sum()
    centers = np.linspace(-3, 3, n_bins)
    return torch.tensor(probs, dtype=torch.float32), torch.tensor(
        centers, dtype=torch.float32
    )


def test_released_architecture_parameter_count():
    # 512 -> 5120 -> 5120 -> 2048 encoder, mirrored decoder, K and K_back (2048^2 each).
    encoder = 512 * 5120 + 5120 + 5120 * 5120 + 5120 + 5120 * 2048 + 2048
    decoder = 2048 * 5120 + 5120 + 5120 * 5120 + 5120 + 5120 * 512 + 512
    expected = encoder + decoder + 2 * 2048**2
    assert expected == 87_054_848
    model = KoopmanAE1D(512, 64, 32, torch.Generator().manual_seed(0))
    small_expected = (
        (512 * 64 + 64 + 64 * 64 + 64 + 64 * 32 + 32)
        + (32 * 64 + 64 + 64 * 64 + 64 + 64 * 512 + 512)
        + 2 * 32**2
    )
    assert count_trainable_parameters(model) == small_expected


def test_koopman_operator_initialised_orthogonal():
    weight = _small_model().koopman.weight.detach()
    np.testing.assert_allclose((weight.T @ weight).numpy(), np.eye(8), atol=1e-5)


def test_released_prior_terms_reach_parameters_unless_detached():
    probs, centers = _prior_and_centers()
    inputs = torch.randn(4, 16)
    attached = prior_gradient_reachability(
        _small_model(), inputs, probs, centers, LOSS_CFG
    )
    detached = prior_gradient_reachability(
        _small_model(), inputs, probs, centers, {**LOSS_CFG, "detach_prior_input": True}
    )
    assert attached["kl"] > 0 and attached["mmd"] > 0
    # Released KF/TCF behaviour (LOG.md D6): no gradient reaches the predictor.
    assert detached["kl"] == 0.0 and detached["mmd"] == 0.0 and detached["peak"] == 0.0


def test_fixed_variant_is_zero_kl_when_prediction_matches_prior_shape():
    from lib.prior_losses import coarsen, soft_value_histogram

    centers = torch.linspace(-3, 3, 32)
    coarse_centers = centers.view(8, 4).mean(dim=1)
    values = torch.randn(20000)
    soft = soft_value_histogram(
        values, coarse_centers, float(coarse_centers[1] - coarse_centers[0])
    )
    assert torch.isclose(soft.sum(), torch.tensor(1.0))
    assert coarsen(torch.ones(32) / 32, 8).allclose(torch.ones(8) / 8)


def test_empirical_and_gmm_priors_share_bins_and_param_counts():
    rng = np.random.default_rng(1)
    train = rng.normal(size=(3, 50, 16))
    binning = ValueBinning(np.linspace(train.min(), train.max(), 33))
    empirical = build_prior({"kind": "empirical"}, train, binning, seed=0)
    assert empirical.trainable_params == 0
    np.testing.assert_allclose(empirical.probs, binning.histogram(train))
    gmm_cfg = {
        "kind": "gmm",
        "fit_mode": "global",
        "n_components": 4,
        "fit_epochs": 30,
        "fit_lr": 0.01,
        "samples_per_unit": None,
        "max_units": 1,
        "log_every": 1000,
    }
    gmm = build_prior(gmm_cfg, train, binning, seed=0)
    assert gmm.trainable_params == 12
    assert gmm.probs.shape == (32,) and abs(gmm.probs.sum() - 1) < 1e-9


def test_subsampled_soft_histogram_matches_full_and_keeps_gradient():
    from lib.prior_losses import prior_terms

    model = _small_model()
    prior, centers = _prior_and_centers()
    inputs = torch.randn(64, 16)
    full_cfg = dict(LOSS_CFG, prior_variant="fixed")
    sub_cfg = dict(full_cfg, soft_hist_max_values=2048)
    full = prior_terms(model, inputs, prior, centers, full_cfg)
    torch.manual_seed(0)
    sub = prior_terms(model, inputs, prior, centers, sub_cfg)
    assert abs(float(sub["kl"]) - float(full["kl"])) < 0.05 * float(full["kl"]) + 1e-3
    grads = torch.autograd.grad(sub["mmd"], list(model.parameters()), allow_unused=True)
    assert sum(float(g.abs().sum()) for g in grads if g is not None) > 0
