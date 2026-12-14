"""Focused tests of the parameter-matched classical control (lib/classical.py)."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
import torch
from common import PROJECT_DIR, REPO_ROOT
from lib.classical import ClassicalMLP
from lib.data import mnist_raw_dir
from lib.runner import _validate_config

from runtime_lib import run_from_project


def _model(hidden_units=9, classes=2):
    return ClassicalMLP(8, hidden_units, classes, 1.0, torch.float64, "cpu")


def test_parameter_count_matches_declared_control():
    model = _model()
    assert model.num_parameters == 8 * 9 + 9 + 9 * 2 + 2 == 101
    # Matching criterion fixed before the Phase 5 runs: within 10 % of both quantum models.
    for quantum_parameters in (96, 112):
        assert (
            abs(model.num_parameters - quantum_parameters) / quantum_parameters <= 0.10
        )


def test_forward_shapes_and_gradient_flow():
    model = _model()
    theta = model.initial_parameters("glorot", 1.0, torch.Generator().manual_seed(0))
    assert theta.shape == (model.num_parameters,)
    theta.requires_grad_(True)
    logits, states = model.forward(theta, torch.rand(5, 8, dtype=torch.float64))
    assert logits.shape == (5, 2) and states is None
    logits.sum().backward()
    assert torch.isfinite(theta.grad).all() and theta.grad.abs().sum() > 0


def test_seeded_initialisation_is_deterministic_and_rejects_unknown_init():
    model = _model()
    first = model.initial_parameters("glorot", 1.0, torch.Generator().manual_seed(3))
    second = model.initial_parameters("glorot", 1.0, torch.Generator().manual_seed(3))
    assert torch.equal(first, second)
    with pytest.raises(ValueError):
        model.initial_parameters("uniform_2pi", 0.1, torch.Generator().manual_seed(3))


def test_weighted_client_gradients_equal_centralized_gradient():
    # Basis of the centralized control: with full local batches the federated
    # aggregate of raw gradients is the full-pool gradient.
    model = _model()
    generator = torch.Generator().manual_seed(1)
    theta = model.initial_parameters("glorot", 1.0, generator)
    features = torch.rand(120, 8, dtype=torch.float64, generator=generator)
    labels = torch.randint(0, 2, (120,), generator=generator)

    def gradient(rows):
        local = theta.clone().requires_grad_(True)
        logits, _ = model.forward(local, features[rows])
        loss = torch.nn.functional.cross_entropy(logits, labels[rows])
        return torch.autograd.grad(loss, local)[0]

    central = gradient(torch.arange(120))
    chunks = torch.tensor_split(torch.arange(120), 6)
    federated = sum(len(rows) / 120 * gradient(rows) for rows in chunks)
    assert torch.allclose(central, federated, atol=1e-12)


def test_fqngd_is_refused_for_the_classical_backend():
    cfg = json.loads((PROJECT_DIR / "configs" / "defaults.json").read_text())
    cfg["model"].update(backend="classical", hidden_units=9)
    cfg["seed"] = 0
    with pytest.raises(ValueError, match="fqngd needs the quantum geometric tensor"):
        _validate_config(cfg)


@pytest.mark.skipif(
    not (
        mnist_raw_dir({"data_root": str(REPO_ROOT / "data")})
        / "train-images-idx3-ubyte.gz"
    ).is_file(),
    reason="MNIST archives not present under data/qfl_natural_gradient (see the README Data section)",
)
def test_classical_tiny_run(tmp_path):
    original_cwd = Path.cwd()
    try:
        run_dir = run_from_project(
            PROJECT_DIR,
            ["--config", "configs/smoke_classical.json", "--outdir", str(tmp_path)],
        )
    finally:
        os.chdir(original_cwd)
    metrics = json.loads((run_dir / "metrics.json").read_text())
    log_text = (run_dir / "run.log").read_text()
    assert "DATASET_READY" in log_text and "METRICS_WRITTEN" in log_text
    assert (
        metrics["backend"] == "classical" and metrics["resources"]["parameters"] == 101
    )
    assert metrics["resources"]["gradient_circuits_per_client_step"] is None
    assert len(metrics["cost_curve"]) == 4
