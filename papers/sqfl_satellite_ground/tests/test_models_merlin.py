"""Tests of the MerLin dual-rail sQNN adaptation (Phase 4)."""

from __future__ import annotations

import json
import math

import numpy as np
import perceval as pcvl
import pytest
import torch
from common import PROJECT_DIR  # noqa: F401  (puts the paper on sys.path)
from lib.models import build_model
from lib.models_merlin import DualRailSQNN

MODEL_CFG = {
    "kind": "dual_rail_sqnn",
    "num_qubits": 4,
    "num_layers": 10,
    "beta": 5.0,
    "pole_trainable": True,
    "pole_init": [0.0, 0.0],
    "angle_init_scale": 2 * math.pi,
    "encoding_scale": math.pi,
    "computation_space": "unbunched",
}


def make_model(**overrides) -> DualRailSQNN:
    return build_model(
        {**MODEL_CFG, **overrides}, num_features=16, num_classes=4, dtype=torch.float64
    )


def test_parameter_groups_match_gate_sqnn():
    model = make_model()
    assert model.groups == ("pole", "angle")
    assert model.group_sizes() == {"pole": 2, "angle": 80}
    params = model.init_parameters(torch.Generator().manual_seed(0))
    assert params["pole"].tolist() == [0.0, 0.0]
    assert params["angle"].shape == (80,)
    assert (
        float(params["angle"].min()) >= 0.0
        and float(params["angle"].max()) < 2 * math.pi
    )


def test_initialisation_is_seeded():
    model = make_model()
    first = model.init_parameters(torch.Generator().manual_seed(3))["angle"]
    second = model.init_parameters(torch.Generator().manual_seed(3))["angle"]
    assert torch.equal(first, second)


def test_pole_block_is_identity_at_zero():
    # PS(azimuth=0), BS, PS(pi + 0), BS, PS(pi) on one pair must be the identity.
    circuit = pcvl.Circuit(2)
    circuit.add(0, pcvl.PS(0.0))
    circuit.add(0, pcvl.BS())
    circuit.add(0, pcvl.PS(math.pi))
    circuit.add(0, pcvl.BS())
    circuit.add(0, pcvl.PS(math.pi))
    unitary = np.array(circuit.compute_unitary())
    assert np.allclose(np.abs(unitary), np.eye(2), atol=1e-12)


@pytest.mark.parametrize("space, outcomes", [("unbunched", 70), ("fock", 330)])
def test_computation_space_reaches_the_layer(space, outcomes):
    model = make_model(computation_space=space)
    assert len(model.layer.output_keys) == outcomes
    assert model.detector_model == (
        "threshold" if space == "unbunched" else "photon-number-resolving"
    )


def test_logits_shape_and_gradients():
    model = make_model()
    params = model.init_parameters(torch.Generator().manual_seed(1))
    params = {k: v.clone().requires_grad_() for k, v in params.items()}
    params["pole"] = torch.tensor([0.3, 0.2], dtype=torch.float64, requires_grad=True)
    features = torch.rand(
        5, 16, dtype=torch.float64, generator=torch.Generator().manual_seed(2)
    )
    logits = model.logits(params, features)
    assert logits.shape == (5, 4)
    # Each logit is beta * (photon-number difference) with at most one photon
    # per mode after collision-free postselection.
    assert float(logits.abs().max()) <= 5.0 + 1e-9
    loss = model.training_loss(params, features, torch.tensor([0, 1, 2, 3, 0]))
    loss.backward()
    assert float(params["pole"].grad.abs().sum()) > 0
    assert float(params["angle"].grad.abs().sum()) > 0


def test_pole_changes_the_readout():
    model = make_model()
    params = model.init_parameters(torch.Generator().manual_seed(1))
    features = torch.rand(
        4, 16, dtype=torch.float64, generator=torch.Generator().manual_seed(5)
    )
    at_z = model.logits(params, features)
    rotated = model.logits(
        {**params, "pole": torch.tensor([1.0, 0.4], dtype=torch.float64)}, features
    )
    assert not torch.allclose(at_z, rotated)


def test_collision_free_fraction_is_a_probability():
    model = make_model()
    params = model.init_parameters(torch.Generator().manual_seed(1))
    features = torch.rand(
        6, 16, dtype=torch.float64, generator=torch.Generator().manual_seed(4)
    )
    kept = model.collision_free_fraction(params, features)
    assert kept.shape == (6,)
    assert bool(((kept > 0) & (kept <= 1 + 1e-9)).all())


def test_merlin_configs_select_the_adaptation():
    for name in (
        "e1_proposed_merlin",
        "e2_quantum_fl_merlin",
        "e3_standalone_merlin",
        "smoke_merlin",
    ):
        cfg = json.loads((PROJECT_DIR / "configs" / f"{name}.json").read_text())
        assert cfg["model"]["kind"] == "dual_rail_sqnn"
        assert cfg["model"]["computation_space"] == "unbunched"
