"""Phase 5 fair baseline (arm A3): parameter-matched Gaussian-mixture prior."""

from __future__ import annotations

import json

import numpy as np
from common import PROJECT_DIR
from lib.priors import ValueBinning, build_prior
from lib.qcbm import expected_parameter_count

CONFIGS = PROJECT_DIR / "configs"


def _gmm_prior(seed: int, n_components: int = 6):
    rng = np.random.default_rng(3)
    train = rng.normal(size=(3, 40, 16))
    binning = ValueBinning(np.linspace(train.min(), train.max(), 33))
    prior_cfg = {
        "kind": "gmm",
        "fit_mode": "global",
        "n_components": n_components,
        "fit_epochs": 20,
        "fit_lr": 0.01,
        "samples_per_unit": 500,
        "max_units": 1,
        "log_every": 1000,
    }
    return build_prior(prior_cfg, train, binning, seed)


def test_mixture_config_matches_the_qcbm_parameter_count_and_settings():
    gmm = json.loads((CONFIGS / "e1_ks_gmm_classical.json").read_text())
    qcbm = json.loads((CONFIGS / "e1_ks_reduced.json").read_text())
    assert 3 * gmm["prior"]["n_components"] == expected_parameter_count(
        qcbm["prior"]["n_qubits"], qcbm["prior"]["n_layers"]
    )
    for section in ("dataset", "model", "loss", "training", "evaluation"):
        assert gmm[section] == qcbm[section], section
    for key in ("n_bins", "fit_mode", "fit_epochs", "max_units"):
        assert gmm["prior"][key] == qcbm["prior"][key], key


def test_mixture_fit_is_seeded_and_normalised():
    first, second, other = _gmm_prior(0), _gmm_prior(0), _gmm_prior(1)
    np.testing.assert_array_equal(first.probs, second.probs)
    assert not np.array_equal(first.probs, other.probs)
    assert first.trainable_params == 18
    assert abs(first.probs.sum() - 1) < 1e-12 and np.all(first.probs >= 0)
    assert first.fit["final_unit_losses"][0] > 0


def test_fair_sweep_plans_use_the_s1_seeds_and_the_mixture_config():
    main = json.loads((CONFIGS / "sweeps" / "e1_main.json").read_text())
    fair = json.loads((CONFIGS / "sweeps" / "e1_fair_gmm.json").read_text())
    assert fair["seeds"] == main["seeds"]
    (candidate,) = fair["candidates"]
    assert candidate["config"] == "configs/e1_ks_gmm_classical.json"
    assert candidate["args"] == main["candidates"][0]["args"]
