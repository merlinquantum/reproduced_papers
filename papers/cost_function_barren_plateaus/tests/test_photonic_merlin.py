"""Tests for the Phase 4 MerLin adaptation (lib/photonic_merlin.py, lib/photonic_experiments.py)."""

from __future__ import annotations

import json
import math
import os
from itertools import permutations
from pathlib import Path

import numpy as np
import pytest
import torch
from common import PROJECT_DIR, build_project_cli_parser

pytest.importorskip("merlin")
pcvl = pytest.importorskip("perceval")

from cost_function_barren_plateaus.lib.photonic_merlin import (  # noqa: E402
    PhotonicCostModel,
    alternating_input_state,
    brickwall_mesh,
    central_cell,
    mesh_cells,
    resolve_depth,
    sample_cost_gradients,
)

from runtime_lib import run_from_project  # noqa: E402


def _random_phases(model: PhotonicCostModel, seed: int, batch: int = 1) -> torch.Tensor:
    rng = np.random.default_rng(seed)
    return torch.as_tensor(rng.uniform(0, 2 * math.pi, (batch, model.n_parameters)))


def _mesh_unitary(n_modes: int, depth: int, phases: np.ndarray) -> np.ndarray:
    circuit = brickwall_mesh(n_modes, depth)
    for parameter in circuit.get_parameters():
        parameter.set_value(float(phases[int(parameter.name.split("_")[1])]))
    return np.array(circuit.compute_unitary())


def _permanent(matrix: np.ndarray) -> complex:
    size = matrix.shape[0]
    return sum(
        np.prod([matrix[row, column] for row, column in enumerate(order)])
        for order in permutations(range(size))
    )


def test_input_state_and_single_photon_rejected():
    assert alternating_input_state(3) == [1, 0, 1, 0, 1, 0]
    with pytest.raises(ValueError, match="at least 2 photons"):
        alternating_input_state(1)


def test_depth_rules():
    assert resolve_depth("m", 8) == 8
    assert resolve_depth(2, 8) == 2
    assert resolve_depth(12, 8) == 8
    with pytest.raises(ValueError):
        resolve_depth("deep", 8)
    with pytest.raises(ValueError):
        resolve_depth(0, 8)


@pytest.mark.parametrize("n_modes,depth", [(4, 1), (6, 2), (8, 3), (8, 8)])
def test_mesh_is_a_brick_wall(n_modes, depth):
    cells = mesh_cells(n_modes, depth)
    assert len(brickwall_mesh(n_modes, depth).get_parameters()) == 2 * len(cells)
    for column in range(depth):
        offsets = sorted(cell.first_mode for cell in cells if cell.column == column)
        assert offsets == list(range(column % 2, n_modes - 1, 2))
    assert {cell.theta_index for cell in cells}.isdisjoint(
        {cell.phase_index for cell in cells}
    )
    assert central_cell(cells, 0, n_modes).column == 0


def test_merlin_input_order_matches_perceval_unitary():
    """MerLin must read phases in circuit order; a permanent check pins every index."""
    model = PhotonicCostModel(3, 3, "fock")
    phases = _random_phases(model, seed=5)[0].numpy()
    unitary = _mesh_unitary(model.n_modes, model.depth, phases)
    probabilities = (
        model.probabilities(torch.as_tensor(phases)[None])[0].detach().numpy()
    )
    modes = model.target_modes
    for key, probability in zip(model.output_keys, probabilities):
        if max(key) > 1:
            continue
        outputs = [j for j, photons in enumerate(key) if photons]
        expected = abs(_permanent(unitary[np.ix_(outputs, modes)])) ** 2
        assert probability == pytest.approx(expected, abs=1e-12)


def test_identity_mesh_has_zero_costs_and_random_mesh_is_faithful():
    model = PhotonicCostModel(4, 2, "fock")
    assert model.exact_costs(np.zeros(model.n_parameters)) == {
        "global": 0.0,
        "local": 0.0,
    }
    with torch.no_grad():
        costs = model.costs(
            model.probabilities(_random_phases(model, seed=1, batch=50))
        )
    global_cost, local_cost = costs["global"].numpy(), costs["local"].numpy()
    assert np.all(local_cost <= global_cost + 1e-12)
    assert np.all(global_cost <= model.n_photons * local_cost + 1e-12)
    assert np.all(costs["mean_photon_local"].numpy() >= -1e-12)


def test_depth_one_costs_equal_the_paper_warmup_costs():
    """At depth 1 the mesh is the photonic product ansatz: C_G = 1 - prod cos^2, C_L = 1 - mean cos^2."""
    model = PhotonicCostModel(4, 1, "fock")
    phases = _random_phases(model, seed=3)[0].numpy()
    stay = np.array(
        [math.cos(phases[cell.theta_index] / 2) ** 2 for cell in model.cells]
    )
    exact = model.exact_costs(phases)
    assert exact["global"] == pytest.approx(1 - np.prod(stay), abs=1e-12)
    assert exact["local"] == pytest.approx(1 - stay.mean(), abs=1e-12)


def test_unbunched_is_fock_conditioned_on_no_bunching():
    fock, unbunched = (
        PhotonicCostModel(3, 3, "fock"),
        PhotonicCostModel(3, 3, "unbunched"),
    )
    phases = _random_phases(fock, seed=7)
    with torch.no_grad():
        fock_probabilities = fock.probabilities(phases)[0].numpy()
        unbunched_probabilities = unbunched.probabilities(phases)[0].numpy()
    restricted = np.array(
        [
            fock_probabilities[fock.output_keys.index(key)]
            for key in unbunched.output_keys
        ]
    )
    assert all(max(key) <= 1 for key in unbunched.output_keys)
    np.testing.assert_allclose(
        unbunched_probabilities, restricted / restricted.sum(), atol=1e-12
    )


def test_batched_gradients_equal_single_circuit_gradients():
    model = PhotonicCostModel(3, 2, "fock")
    phases = _random_phases(model, seed=11, batch=4).requires_grad_(True)
    (batched,) = torch.autograd.grad(
        model.costs(model.probabilities(phases))["local"].sum(), phases
    )
    for row in range(4):
        single = phases[row : row + 1].detach().clone().requires_grad_(True)
        (gradient,) = torch.autograd.grad(
            model.costs(model.probabilities(single))["local"].sum(), single
        )
        np.testing.assert_allclose(
            batched[row].numpy(), gradient[0].numpy(), atol=1e-12
        )


def test_light_cone_of_the_local_cost():
    """At depth 1 the click probability of mode 0 depends only on the cell on modes (0, 1)."""
    model = PhotonicCostModel(3, 1, "fock")
    phases = _random_phases(model, seed=2).requires_grad_(True)
    probabilities = model.probabilities(phases)
    click_mode_zero = probabilities @ model._target_clicks[:, 0]
    (gradient,) = torch.autograd.grad(click_mode_zero.sum(), phases)
    first_cell = next(cell for cell in model.cells if cell.first_mode == 0)
    others = [i for i in range(model.n_parameters) if i != first_cell.theta_index]
    assert abs(gradient[0, first_cell.theta_index]) > 1e-6
    np.testing.assert_allclose(gradient[0, others].numpy(), 0.0, atol=1e-12)


def test_gradient_sampler_is_seeded_and_shaped():
    model = PhotonicCostModel(2, 2, "fock")
    first = sample_cost_gradients(model, 30, 7, np.random.default_rng(4))
    second = sample_cost_gradients(model, 30, 7, np.random.default_rng(4))
    assert first["global_gradients"].shape == (30, model.n_parameters)
    np.testing.assert_array_equal(first["local_gradients"], second["local_gradients"])


def test_finite_shot_estimates_are_unbiased_and_fock_only():
    model = PhotonicCostModel(3, 2, "fock")
    phases = _random_phases(model, seed=9)[0].numpy()
    exact = model.exact_costs(phases)
    rng = np.random.default_rng(0)
    shots = 200_000
    for cost in ("global", "local"):
        estimates = [model.estimate_cost(phases, cost, shots, rng) for _ in range(5)]
        standard_error = math.sqrt(max(exact[cost] * (1 - exact[cost]), 1e-12) / shots)
        assert abs(np.mean(estimates) - exact[cost]) < 5 * standard_error
    with pytest.raises(ValueError, match="fock"):
        PhotonicCostModel(3, 2, "unbunched").estimate_cost(phases, "local", 10, rng)


def test_cli_accepts_photonic_flags():
    parser, _ = build_project_cli_parser()
    args = parser.parse_args(
        [
            "--experiment",
            "photonic_training",
            "--n-photons",
            "5",
            "--photonic-cost",
            "global",
        ]
    )
    assert (args.experiment, args.n_photons, args.photonic_cost) == (
        "photonic_training",
        5,
        "global",
    )


def _run(argv: list[str]) -> Path:
    original_cwd = Path.cwd()
    try:
        return run_from_project(PROJECT_DIR, argv)
    finally:
        os.chdir(original_cwd)


@pytest.mark.parametrize("space", ["fock", "unbunched"])
def test_photonic_variance_smoke_run_uses_the_configured_space(tmp_path, space):
    config = json.loads((PROJECT_DIR / "configs" / "smoke_merlin.json").read_text())
    config["photonic_variance"]["computation_space"] = space
    config_path = tmp_path / f"smoke_{space}.json"
    config_path.write_text(json.dumps(config))
    run_dir = _run(
        ["--config", str(config_path), "--outdir", str(tmp_path), "--seed", "42"]
    )
    status = json.loads((run_dir / "run_status.json").read_text())
    assert status["status"] == "COMPLETED"
    metrics = json.loads((run_dir / "metrics.json").read_text())
    assert metrics["adaptation"] == "merlin"
    assert metrics["hardware"]["computation_space"] == space.upper()
    grid = {(row["n_photons"], row["depth_rule"]) for row in metrics["rows"]}
    assert grid == {(2, "1"), (2, "m"), (3, "1"), (3, "m")}
    assert all(row["samples"] == 40 for row in metrics["rows"])
    assert metrics["total_faithfulness_violations"] == 0
    if space == "unbunched":
        assert all(
            row["mean_collision_free_probability"] == pytest.approx(1.0)
            for row in metrics["rows"]
        )
    log = (run_dir / "run.log").read_text()
    assert log.count("EVALUATION_COMPLETED | experiment=photonic_variance") == 4


def test_photonic_training_smoke_run(tmp_path):
    run_dir = _run(
        [
            "--config",
            "configs/smoke_merlin.json",
            "--experiment",
            "photonic_training",
            "--photonic-cost",
            "global",
            "--outdir",
            str(tmp_path),
        ]
    )
    status = json.loads((run_dir / "run_status.json").read_text())
    assert status["status"] == "COMPLETED"
    metrics = json.loads((run_dir / "metrics.json").read_text())
    assert (metrics["cost"], metrics["n_photons"], metrics["depth"]) == ("global", 3, 2)
    assert metrics["optimizer"]["inner_solver"] == "cobyla"
    assert metrics["iterations"] == 5
    assert metrics["hardware"]["computation_space"] == "FOCK"
    log = (run_dir / "run.log").read_text()
    assert "TRAINING_STARTED" in log and log.count("TRAIN_ITERATION_COMPLETED") == 5
