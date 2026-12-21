from __future__ import annotations

import itertools
import json

import numpy as np
import pytest
import torch
from common import load_runtime_ready_config
from lib.photonic_merlin import build_layer, expectation_and_gradient, sample_phases
from lib.photonic_merlin_vqe import pair_ring_bonds, pair_ring_weights
from lib.runner import train_and_evaluate

DTYPE = torch.float64
DEVICE = torch.device("cpu")


def test_pair_ring_bonds_form_a_ring_without_double_counting():
    assert pair_ring_bonds(4) == [(0, 1)]
    assert pair_ring_bonds(6) == [(0, 1), (1, 2), (2, 0)]
    assert len(pair_ring_bonds(12)) == 6


def test_pair_ring_weights_match_a_direct_evaluation():
    keys = [
        (1, 0, 1, 0, 1, 0),
        (1, 0, 0, 1, 1, 0),
        (1, 1, 0, 0, 0, 1),
        (0, 1, 0, 1, 0, 1),
    ]
    weights = pair_ring_weights(keys, DTYPE, DEVICE)
    # Z = (+1, +1, +1): 3 bonds of +1. Z = (+1, -1, +1): -1 - 1 + 1.
    # Z = (0, 0, -1): every bond contains a zero. Z = (-1, -1, -1): 3.
    assert weights.tolist() == [3.0, -1.0, 0.0, 3.0]


@pytest.mark.parametrize("num_modes", [4, 6, 8])
def test_ground_energy_is_the_minimum_over_collision_free_patterns(num_modes):
    layer, _, _ = build_layer(
        num_modes, 2, 1, "mirrored", 0.7, "unbunched", DTYPE, DEVICE
    )
    weights = pair_ring_weights(layer.output_keys, DTYPE, DEVICE)
    brute_force = min(
        sum(
            (pattern[2 * j] - pattern[2 * j + 1])
            * (pattern[2 * k] - pattern[2 * k + 1])
            for j, k in pair_ring_bonds(num_modes)
        )
        for occupied in itertools.combinations(range(num_modes), num_modes // 2)
        for pattern in [[1 if mode in occupied else 0 for mode in range(num_modes)]]
    )
    assert float(weights.min()) == brute_force
    assert len(layer.output_keys) == len(
        list(itertools.combinations(range(num_modes), num_modes // 2))
    )


def test_identity_start_is_not_stationary_thanks_to_the_preparation_column():
    """Without the preparation column the input is an eigenstate of H and an
    identity circuit has zero gradient; with it the gradient is non-zero."""
    gradients = {}
    for preparation_theta in (0.0, 0.7853981633974483):
        layer, layout, _ = build_layer(
            6, 3, 2, "mirrored", preparation_theta, "unbunched", DTYPE, DEVICE
        )
        weights = pair_ring_weights(layer.output_keys, DTYPE, DEVICE)
        phases = sample_phases(
            "identity_block",
            "mirrored",
            layout,
            4,
            torch.Generator().manual_seed(0),
            DTYPE,
        )
        _, gradients[preparation_theta] = expectation_and_gradient(
            layer, weights, phases, 4
        )
    assert gradients[0.0].abs().max() < 1e-9
    assert gradients[0.7853981633974483].abs().max() > 1e-3


def test_reduced_photonic_vqe_run(tmp_path):
    cfg = load_runtime_ready_config("merlin_vqe_reduced")
    run_dir = tmp_path / "run"
    train_and_evaluate(cfg, run_dir)
    status = json.loads((run_dir / "run_status.json").read_text())
    metrics = json.loads((run_dir / "metrics.json").read_text())
    assert status["status"] == "COMPLETED"
    assert status["selection"]["name"] == "final_energy_mean"
    assert metrics["objective"] == "energy" and metrics["experiment"] == "merlin_vqe"
    assert metrics["hardware"]["photon_number"] == 3
    start = {
        arm: values["repetitions"][0]["evaluations"][0]["energy"]["mean"]
        for arm, values in metrics["arms"].items()
    }
    # Identity-block and all-zero circuits are both the identity at the start.
    assert start["identity_block"] == pytest.approx(start["zeros"], abs=1e-12)
    for values in metrics["arms"].values():
        evaluations = values["repetitions"][0]["evaluations"]
        assert evaluations[-1]["energy"]["mean"] >= metrics["exact_ground_energy"]
        # Adam with a small step on exact gradients lowers the mean energy.
        assert evaluations[-1]["energy"]["mean"] < evaluations[0]["energy"]["mean"]
    curves = np.load(run_dir / "training_curves.npz")
    assert curves["random/rep0/gradient_variance"].shape == (
        5,
        curves["layout/modes"].shape[0],
    )


def test_photonic_vqe_rejects_a_data_input(tmp_path):
    cfg = load_runtime_ready_config("merlin_vqe_reduced")
    cfg["photonic"] = {**cfg["photonic"], "input": "mnist_amplitude"}
    with pytest.raises(ValueError, match="prepared_fock"):
        train_and_evaluate(cfg, tmp_path / "run")
