"""Tests of the photonic MerLin adaptation (lib/models_merlin.py)."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np
import pytest
import torch
from common import PROJECT_DIR
from lib.circuit import butterfly_layers
from lib.models import build_regressor
from lib.models_merlin import (
    PhotonicButterflyLayer,
    photonic_butterfly_circuit,
    photonic_input_state,
)

from runtime_lib import run_from_project

PHOTONIC_OPTIONS = {
    "input_state": "magic",
    "computation_space": "unbunched",
    "encoding_scale": math.pi,
}


def _expected_unitary(n_modes, thetas, phases):
    """Butterfly of real two-mode rotations with phases after layer 1."""
    unitary = np.eye(n_modes, dtype=complex)
    index = 0
    for layer_index, pairs in enumerate(butterfly_layers(n_modes)):
        layer = np.eye(n_modes, dtype=complex)
        for first, second in pairs:
            # Perceval BS.Ry(theta) rotates by theta / 2.
            cosine, sine = math.cos(thetas[index] / 2), math.sin(thetas[index] / 2)
            layer[first, first], layer[first, second] = cosine, -sine
            layer[second, first], layer[second, second] = sine, cosine
            index += 1
        unitary = layer @ unitary
        if layer_index == 0:
            unitary = np.diag(np.exp(1j * np.asarray(phases))) @ unitary
    return unitary


@pytest.mark.parametrize("n_modes", [4, 8])
def test_circuit_is_the_butterfly_of_beam_splitters(n_modes):
    rng = np.random.default_rng(0)
    circuit = photonic_butterfly_circuit(n_modes)
    n_angles = (n_modes // 2) * int(math.log2(n_modes))
    thetas = rng.uniform(-math.pi, math.pi, n_angles)
    phases = rng.uniform(-math.pi, math.pi, n_modes)
    names = [parameter.name for parameter in circuit.get_parameters()]
    assert sorted(names) == sorted(
        [f"theta_{k}" for k in range(n_angles)] + [f"x_{m}" for m in range(n_modes)]
    )
    for parameter in circuit.get_parameters():
        kind, index = parameter.name.split("_")
        parameter.set_value(
            float(thetas[int(index)] if kind == "theta" else phases[int(index)])
        )
    computed = np.asarray(circuit.compute_unitary())
    assert np.allclose(computed, _expected_unitary(n_modes, thetas, phases), atol=1e-12)


def test_input_states_have_half_filling():
    magic = photonic_input_state(8, "magic")
    assert len(magic) == 4
    assert all(sum(state) == 4 for state in magic.keys())
    assert photonic_input_state(8, "product") == [0, 0, 1, 1, 0, 0, 1, 1]
    with pytest.raises(ValueError):
        photonic_input_state(8, "vacuum")


def test_layer_shape_parameters_space_and_gradients():
    torch.manual_seed(0)
    layer = PhotonicButterflyLayer(8, "magic", "unbunched", math.pi)
    assert layer.n_photons == 4
    assert sum(parameter.numel() for parameter in layer.parameters()) == 12
    assert layer.computation_space == "unbunched"
    strategy = layer.quantum_layer.measurement_strategy
    assert "unbunched" in str(strategy.computation_space).lower()
    inputs = torch.rand(5, 8, dtype=torch.float64, requires_grad=True)
    outputs = layer(inputs)
    assert outputs.shape == (5, 8)
    # Occupations sum to the photon number, so 1 - 2 * occupation sums to 0.
    assert torch.allclose(
        outputs.sum(dim=1), torch.zeros(5, dtype=torch.float64), atol=1e-9
    )
    outputs.pow(2).sum().backward()
    assert inputs.grad.abs().max() > 1e-6
    assert all(
        parameter.grad is not None and parameter.grad.abs().max() > 1e-6
        for parameter in layer.parameters()
    )


def test_magic_input_makes_the_outputs_depend_on_the_data():
    torch.manual_seed(0)
    inputs = torch.rand(64, 8, dtype=torch.float64) * 2 - 1
    spreads = {}
    for kind in ("magic", "product"):
        torch.manual_seed(1)
        layer = PhotonicButterflyLayer(8, kind, "unbunched", math.pi)
        spreads[kind] = layer(inputs).std(dim=0).mean().item()
    assert spreads["magic"] > 10 * spreads["product"]


def test_regressor_receives_config_values_and_is_seeded():
    model_cfg = {
        "outer_width": 16,
        "central_width": 8,
        "central": "merlin_butterfly",
        "photonic": dict(PHOTONIC_OPTIONS, input_state="product", encoding_scale=1.5),
    }
    torch.manual_seed(3)
    first = build_regressor(6, model_cfg)
    torch.manual_seed(3)
    second = build_regressor(6, model_cfg)
    assert first.central.input_state_kind == "product"
    assert first.central.encoding_scale == 1.5
    assert first.central_parameter_count() == 12
    for a, b in zip(first.parameters(), second.parameters()):
        assert torch.equal(a, b)
    first.to(torch.float32)
    prediction = first(torch.rand(4, 6, dtype=torch.float32))
    assert prediction.shape == (4,) and prediction.dtype == torch.float32
    with pytest.raises(ValueError):
        build_regressor(6, dict(model_cfg, photonic=None))


def test_shared_runtime_runs_the_merlin_smoke_config(tmp_path):
    original_cwd = Path.cwd()
    try:
        run_dir = run_from_project(
            PROJECT_DIR,
            ["--config", "configs/smoke_merlin.json", "--outdir", str(tmp_path)],
        )
    finally:
        os.chdir(original_cwd)
    status = json.loads((run_dir / "run_status.json").read_text(encoding="utf-8"))
    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    snapshot = json.loads(
        (run_dir / "config_snapshot.json").read_text(encoding="utf-8")
    )
    assert status["status"] == "COMPLETED"
    assert set(metrics["summary"]) == {"actual", "missforest", "merlin_8m_magic"}
    photonic = snapshot["methods"][-1]["model"]["photonic"]
    assert photonic == PHOTONIC_OPTIONS
