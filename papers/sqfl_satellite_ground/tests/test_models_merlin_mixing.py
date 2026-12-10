"""Tests of the pair-mixing MerLin variant (Phase 4 amendment)."""

from __future__ import annotations

import json
import math

import numpy as np
import perceval as pcvl
import pytest
import torch
from common import PROJECT_DIR  # noqa: F401  (puts the paper on sys.path)
from lib.models import build_model
from lib.models_merlin_mixing import (
    PairMixingSQNN,
    angle_phase_count,
    build_pair_mixing_circuit,
)

ANGLE_BLOCKS = ["intra", "cross"] * 4 + ["intra"] * 3
MODEL_CFG = {
    "kind": "pair_mixing_sqnn",
    "num_qubits": 4,
    "angle_blocks": ANGLE_BLOCKS,
    "beta": 5.0,
    "pole_trainable": True,
    "pole_init": [0.0, 0.0],
    "angle_init_scale": 2 * math.pi,
    "encoding_scale": math.pi,
    "computation_space": "fock",
}
PAULI_X = np.array([[0, 1], [1, 0]])
PAULI_Y = np.array([[0, -1j], [1j, 0]])
PAULI_Z = np.diag([1, -1])


def make_model(**overrides) -> PairMixingSQNN:
    return build_model(
        {**MODEL_CFG, **overrides}, num_features=16, num_classes=4, dtype=torch.float64
    )


def test_angle_budget_matches_gate_sqnn():
    assert angle_phase_count(4, ANGLE_BLOCKS) == 80
    model = make_model()
    assert model.groups == ("pole", "angle")
    assert model.group_sizes() == {"pole": 2, "angle": 80}
    assert model.init_parameters(torch.Generator().manual_seed(0))["angle"].shape == (
        80,
    )
    circuit = build_pair_mixing_circuit(4, 4, ANGLE_BLOCKS)
    names = [parameter.name for parameter in circuit.get_parameters()]
    assert sum(name.startswith("an") for name in names) == 80
    assert sum(name.startswith("px") for name in names) == 16


def _random_unitary(angle_blocks):
    circuit = build_pair_mixing_circuit(4, 4, angle_blocks)
    rng = np.random.default_rng(0)
    for parameter in circuit.get_parameters():
        parameter.set_value(float(rng.uniform(0.1, 2 * math.pi - 0.1)))
    return np.abs(np.array(circuit.compute_unitary()))


def test_intra_blocks_keep_pairs_separate_and_cross_blocks_couple_them():
    pair_of_mode = np.arange(8) // 2
    across_pairs = pair_of_mode[:, None] != pair_of_mode[None, :]
    assert np.allclose(_random_unitary(["intra"])[across_pairs], 0.0)
    coupled = _random_unitary(["cross"])
    assert coupled[1, 2] > 1e-6 and coupled[3, 4] > 1e-6 and coupled[5, 6] > 1e-6
    # The chain has no coupler between the last and the first pair.
    assert np.allclose(coupled[np.ix_([6, 7], [0, 1])], 0.0)


@pytest.mark.parametrize(
    "polar, azimuth", [(0.0, 0.0), (0.7, 0.0), (1.1, 0.4), (2.5, -1.3)]
)
def test_pole_block_is_a_pauli_axis_readout(polar, azimuth):
    # PS(azimuth) on the top mode, then BS.Ry(polar): one photon in the pair
    # reads <U^dag Z U>, a unit Bloch axis with z component cos(polar).
    block = pcvl.Circuit(2)
    block.add(0, pcvl.PS(azimuth))
    block.add(0, pcvl.BS.Ry(theta=polar))
    unitary = np.array(block.compute_unitary())
    observable = unitary.conj().T @ PAULI_Z @ unitary
    axis = [
        np.real(np.trace(observable @ pauli)) / 2
        for pauli in (PAULI_X, PAULI_Y, PAULI_Z)
    ]
    assert np.isclose(np.linalg.norm(axis), 1.0)
    assert np.isclose(axis[2], math.cos(polar))
    assert np.isclose(math.hypot(axis[0], axis[1]), abs(math.sin(polar)))


def test_untrained_pole_reads_z():
    block = pcvl.Circuit(2)
    block.add(0, pcvl.PS(0.0))
    block.add(0, pcvl.BS.Ry(theta=0.0))
    assert np.allclose(np.array(block.compute_unitary()), np.eye(2))


@pytest.mark.parametrize(
    "space, outcomes, detector",
    [("fock", 330, "photon-number-resolving"), ("unbunched", 70, "threshold")],
)
def test_computation_space_reaches_the_layer(space, outcomes, detector):
    model = make_model(computation_space=space)
    assert len(model.layer.output_keys) == outcomes
    assert model.detector_model == detector


def test_fock_probabilities_are_not_postselected():
    model = make_model()
    params = model.init_parameters(torch.Generator().manual_seed(1))
    features = torch.rand(
        5, 16, dtype=torch.float64, generator=torch.Generator().manual_seed(2)
    )
    probabilities = model._probabilities(model.layer, params, features)
    assert torch.allclose(probabilities.sum(dim=1), torch.ones(5, dtype=torch.float64))
    assert bool((model.collision_free_fraction(params, features) < 1 - 1e-6).all())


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
    # With PNR detection a photon-number difference is bounded by the photon number.
    assert float(logits.abs().max()) <= 5.0 * 4 + 1e-9
    loss = model.training_loss(params, features, torch.tensor([0, 1, 2, 3, 0]))
    loss.backward()
    assert float(params["pole"].grad.abs().sum()) > 0
    assert float(params["angle"].grad.abs().sum()) > 0


def test_every_angle_phase_has_a_gradient():
    model = make_model()
    params = model.init_parameters(torch.Generator().manual_seed(3))
    params = {k: v.clone().requires_grad_() for k, v in params.items()}
    features = torch.rand(
        8, 16, dtype=torch.float64, generator=torch.Generator().manual_seed(4)
    )
    model.training_loss(params, features, torch.tensor([0, 1, 2, 3] * 2)).backward()
    assert bool((params["angle"].grad.abs() > 0).all())


def test_pixels_enter_both_modes_of_a_pair():
    model = make_model()
    params = model.init_parameters(torch.Generator().manual_seed(1))
    base = torch.full((1, 16), 0.3, dtype=torch.float64)
    for pixel in (0, 1):
        moved = base.clone()
        moved[0, pixel] = 0.9
        assert not torch.allclose(
            model.logits(params, base), model.logits(params, moved)
        )


def test_invalid_schedule_is_rejected():
    with pytest.raises(ValueError):
        make_model(angle_blocks=["intra", "diagonal"])
    with pytest.raises(ValueError):
        make_model(angle_blocks=[])


def test_variant_configs_select_the_variant():
    for name in ("e2_proposed_mixing", "e2_quantum_fl_mixing", "smoke_mixing"):
        cfg = json.loads((PROJECT_DIR / "configs" / f"{name}.json").read_text())
        assert cfg["model"]["kind"] == "pair_mixing_sqnn"
        assert cfg["model"]["computation_space"] == "fock"
        assert angle_phase_count(4, cfg["model"]["angle_blocks"]) == 80
