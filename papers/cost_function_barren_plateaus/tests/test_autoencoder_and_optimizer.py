from __future__ import annotations

import common  # noqa: F401  (puts the paper package on sys.path)
import numpy as np
import pytest
from cost_function_barren_plateaus.lib.autoencoder import (
    AutoencoderModel,
    sample_cost_estimate,
)
from cost_function_barren_plateaus.lib.data import (
    autoencoder_ensemble,
    build_dataloader,
)
from cost_function_barren_plateaus.lib.optimizer import (
    OptimizerSettings,
    run_variable_shot_subspace_search,
)

SETTINGS = {
    "subspace_dim": 3,
    "inner_solver": "cobyla",
    "inner_max_evals": 12,
    "inner_step": 0.3,
    "initial_shots": 10,
    "shot_growth": 1.5,
    "max_shots": 100000,
    "patience": 2,
    "max_iterations": 200,
    "target_exact_cost": 1e-3,
}


def test_ensemble_matches_paper_equations():
    members = autoencoder_ensemble(1, 5)
    assert [m.bits for m in members] == [(0, 0, 0, 0, 0, 0), (1, 1, 1, 0, 0, 0)]
    assert [m.probability for m in members] == pytest.approx([2 / 3, 1 / 3])
    with pytest.raises(ValueError):
        build_dataloader({"autoencoder": {"n_a": 1, "n_b": 5}}, split="validation")


def test_identity_circuit_costs_match_input_ensemble():
    # theta = 0 is the identity: C_G' = 1/3 (psi_2 has trash 110..0), C_L' = (1/3)(2/n_B).
    model = AutoencoderModel(1, 6, 2, autoencoder_ensemble(1, 6), "statevector")
    costs = model.exact_costs(np.zeros(model.n_parameters))
    assert costs["global"] == pytest.approx(1 / 3)
    assert costs["local"] == pytest.approx(2 / (3 * 6))


def test_shot_estimates_are_unbiased():
    model = AutoencoderModel(1, 4, 2, autoencoder_ensemble(1, 4), "statevector")
    rng = np.random.default_rng(5)
    theta = rng.uniform(0, 2 * np.pi, model.n_parameters)
    distributions = model.zero_count_distributions(theta)
    exact = model.exact_costs(theta)
    for cost in ("global", "local"):
        estimates = [
            sample_cost_estimate(distributions, model.probabilities, 4, cost, 1000, rng)
            for _ in range(400)
        ]
        standard_error = np.std(estimates) / np.sqrt(len(estimates))
        assert abs(np.mean(estimates) - exact[cost]) < 5 * standard_error


def test_faithfulness_inequality_holds_at_random_parameters():
    model = AutoencoderModel(1, 5, 2, autoencoder_ensemble(1, 5), "statevector")
    rng = np.random.default_rng(6)
    for _ in range(50):
        costs = model.exact_costs(rng.uniform(0, 2 * np.pi, model.n_parameters))
        assert costs["local"] - 1e-12 <= costs["global"] <= 5 * costs["local"] + 1e-12


def test_optimizer_trains_small_local_autoencoder():
    model = AutoencoderModel(1, 3, 1, autoencoder_ensemble(1, 3), "statevector")
    rng = np.random.default_rng(7)
    initial = rng.uniform(0, 2 * np.pi, model.n_parameters)
    settings = OptimizerSettings.from_config(SETTINGS)
    result = run_variable_shot_subspace_search(
        initial,
        lambda t, s: model.estimate_cost(t, "local", s, rng),
        lambda t: model.exact_costs(t)["local"],
        settings,
        rng,
        lambda record, theta: None,
    )
    assert (
        model.exact_costs(result["parameters"])["local"]
        < 0.5 * model.exact_costs(initial)["local"]
    )


def test_optimizer_raises_shots_on_plateau_and_stops_at_cap():
    rng = np.random.default_rng(8)
    records = []
    settings = OptimizerSettings.from_config(
        {**SETTINGS, "max_shots": 30, "max_iterations": 50}
    )
    result = run_variable_shot_subspace_search(
        np.zeros(5),
        lambda theta, shots: 1.0,
        lambda theta: 1.0,
        settings,
        rng,
        lambda record, theta: records.append(record),
    )
    shots_seen = sorted({r.shots_per_evaluation for r in records})
    assert shots_seen == [10, 15, 22, 30]
    assert result["stop_reason"] == "plateau_at_max_shots"
    assert all(r.evaluations <= settings.inner_max_evals for r in records)


def test_optimizer_settings_reject_unknown_solver():
    with pytest.raises(ValueError):
        OptimizerSettings.from_config({**SETTINGS, "inner_solver": "adam"})
