"""Phase 4 photonic Born machine prior (MerLin adaptation)."""

from __future__ import annotations

import json
from math import comb

import merlin as ml
import numpy as np
import pytest
import torch
from common import PROJECT_DIR
from lib.prior_merlin import (
    PhotonicBornMachine,
    contiguous_pooling_matrix,
    fit_photonic_prior_to_histogram,
    spread_input_state,
)
from lib.priors import ValueBinning, build_prior


def test_input_state_spreads_photons_over_first_and_last_mode():
    assert spread_input_state(13, 5) == [1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1]
    assert sum(spread_input_state(9, 3)) == 3


def test_single_photon_is_rejected():
    with pytest.raises(ValueError, match="at least 2 photons"):
        spread_input_state(5, 1)


def test_pooling_covers_every_bin_and_preserves_mass():
    pooling = contiguous_pooling_matrix(1287, 1024)
    assert torch.all(pooling.sum(dim=1) == 1)
    per_bin = pooling.sum(dim=0)
    assert per_bin.min() == 1 and per_bin.max() == 2
    assert int((per_bin == 2).sum()) == 1287 - 1024
    with pytest.raises(ValueError, match="cannot cover"):
        contiguous_pooling_matrix(10, 16)


def test_unbunched_threshold_space_is_used_and_output_is_a_distribution():
    model = PhotonicBornMachine(6, 3, 16, "unbunched", seed=0)
    assert model.layer.computation_space == ml.ComputationSpace.UNBUNCHED
    # Unbunched outcomes have at most one photon per mode: C(6, 3), not C(8, 3).
    assert model.layer.output_size == comb(6, 3)
    assert all(max(pattern) <= 1 for pattern in model.layer.output_keys)
    probs = model().detach()
    assert probs.shape == (16,) and probs.dtype == torch.float64
    assert torch.all(probs >= 0)
    assert abs(float(probs.sum()) - 1.0) < 1e-10


def test_unknown_computation_space_fails():
    with pytest.raises(ValueError, match="computation_space"):
        PhotonicBornMachine(6, 3, 16, "fock", seed=0)


def test_parameters_receive_gradients():
    model = PhotonicBornMachine(6, 3, 16, "unbunched", seed=0)
    assert model.n_params > 0
    torch.sum(model() ** 2).backward()
    grads = [p.grad for p in model.parameters() if p.requires_grad]
    assert grads and all(g is not None and torch.isfinite(g).all() for g in grads)
    assert any(float(g.abs().sum()) > 0 for g in grads)


def test_seeding_is_local_and_deterministic():
    torch.manual_seed(123)
    expected_next = torch.rand(3)
    torch.manual_seed(123)
    first = PhotonicBornMachine(6, 3, 16, "unbunched", seed=7)
    # Building the prior must not consume the global RNG used by the forecaster.
    assert torch.equal(torch.rand(3), expected_next)
    second = PhotonicBornMachine(6, 3, 16, "unbunched", seed=7)
    other = PhotonicBornMachine(6, 3, 16, "unbunched", seed=8)
    assert torch.equal(first(), second())
    assert not torch.equal(first(), other())


def test_fit_reduces_loss_on_a_target_histogram():
    target = torch.softmax(-(torch.linspace(-2, 2, 16) ** 2), dim=0).to(torch.float64)
    _, history = fit_photonic_prior_to_histogram(
        target, 6, 3, "unbunched", 80, 0.05, 0, 1000, "test"
    )
    assert history[-1] < 0.5 * history[0]


def test_build_prior_passes_config_to_the_photonic_model():
    rng = np.random.default_rng(0)
    train = rng.normal(size=(3, 20, 16))
    binning = ValueBinning(np.linspace(train.min(), train.max(), 17))
    prior_cfg = {
        "kind": "photonic",
        "fit_mode": "global",
        "fit_epochs": 3,
        "fit_lr": 0.01,
        "samples_per_unit": 500,
        "max_units": 1,
        "log_every": 100,
        "n_modes": 7,
        "n_photons": 3,
        "computation_space": "unbunched",
    }
    prior = build_prior(prior_cfg, train, binning, seed=0)
    assert prior.kind == "photonic"
    assert prior.probs.shape == (16,) and abs(prior.probs.sum() - 1) < 1e-12
    hardware = prior.fit["photonic"]
    assert hardware["n_modes"] == 7 and hardware["n_photons"] == 3
    assert hardware["n_outcomes"] == comb(7, 3)
    assert hardware["computation_space"] == "unbunched"
    assert hardware["input_state"] == spread_input_state(7, 3)
    assert (
        prior.trainable_params == PhotonicBornMachine(7, 3, 16, "unbunched", 0).n_params
    )


def test_merlin_config_matches_the_qcbm_arm_except_the_prior():
    configs = PROJECT_DIR / "configs"
    merlin = json.loads((configs / "e1_ks_merlin.json").read_text())
    qcbm = json.loads((configs / "e1_ks_reduced.json").read_text())
    for section in ("dataset", "model", "loss", "training", "evaluation"):
        assert merlin[section] == qcbm[section], section
    for key in ("n_bins", "fit_mode", "fit_epochs", "max_units", "log_every"):
        assert merlin["prior"][key] == qcbm["prior"][key], key
    assert merlin["prior"]["kind"] == "photonic"
    assert (
        comb(merlin["prior"]["n_modes"], merlin["prior"]["n_photons"])
        >= merlin["prior"]["n_bins"]
    )
