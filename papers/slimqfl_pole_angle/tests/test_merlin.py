"""Tests of the photonic (MerLin) QSNN adaptation (Phase 4)."""

from __future__ import annotations

import json
import math
import os
from copy import deepcopy
from pathlib import Path

import common
import merlin as ml
import perceval as pcvl
import pytest
import torch
from lib.models import build_model
from lib.models_merlin import (
    ENCODER_PIXEL_ORDER,
    NUM_PAIRS,
    PhotonicQSNN,
    build_circuit,
)

from runtime_lib import run_from_project


def photonic_model(encoding_scale=math.pi, w=1.6, classes=4):
    return PhotonicQSNN(classes, w, encoding_scale, torch.float32)


def random_params(devices, seed):
    generator = torch.Generator().manual_seed(seed)
    return {
        "pole": torch.rand(devices, NUM_PAIRS, generator=generator) * 2 - 1,
        "angle": (torch.rand(devices, 36, generator=generator) * 2 - 1) * math.pi,
    }


def test_fock_space_and_normalisation():
    model = photonic_model()
    assert model.computation_space == ml.ComputationSpace.FOCK
    assert model.pair_difference.shape == (math.comb(8 + 4 - 1, 4), NUM_PAIRS)
    features = torch.rand(2, 5, 16)
    amplitudes = model.amplitudes(random_params(2, 0), features)
    assert amplitudes.shape == (2, 5, 330)
    norms = (amplitudes.abs() ** 2).sum(-1)
    torch.testing.assert_close(norms, torch.ones_like(norms), atol=1e-5, rtol=0)
    assert model.logits(random_params(2, 0), features).shape == (2, 5, 4)


def test_group_sizes_match_gate_model():
    model = photonic_model()
    assert model.group_shapes() == {"pole": (4,), "angle": (36,)}
    circuit = build_circuit()
    names = {parameter.name for parameter in circuit.get_parameters()}
    assert len([n for n in names if n.startswith("px")]) == 16
    assert len([n for n in names if n.startswith("an")]) == 36
    assert len([n for n in names if n.startswith("po")]) == 4
    assert sorted(ENCODER_PIXEL_ORDER) == list(range(16))


def test_readout_beam_splitter_rotates_dual_rail_observable():
    """For one photon in a pair, BS.Ry(theta) then n0 - n1 = cos(theta) Z - sin(theta) X."""
    generator = torch.Generator().manual_seed(3)
    for theta in (0.0, 0.4, 1.3, math.pi / 2, 2.9):
        unitary = torch.tensor(
            pcvl.BS.Ry(theta=theta).compute_unitary(), dtype=torch.complex128
        )
        state = torch.randn(2, generator=generator, dtype=torch.complex128)
        state = state / state.norm()
        rotated = unitary @ state
        measured = rotated[0].abs() ** 2 - rotated[1].abs() ** 2
        z_value = state[0].abs() ** 2 - state[1].abs() ** 2
        x_value = 2 * (state[0].conj() * state[1]).real
        expected = math.cos(theta) * z_value - math.sin(theta) * x_value
        assert abs(float(measured - expected)) < 1e-12


def test_pole_zero_is_default_readout():
    """With the poles at 0 the readout beam splitters are the identity."""
    model = photonic_model()
    params = random_params(1, 1)
    features = torch.rand(1, 4, 16)
    zero = {"pole": torch.zeros(1, NUM_PAIRS), "angle": params["angle"]}
    swapped = {"pole": torch.full((1, NUM_PAIRS), math.pi), "angle": params["angle"]}
    # theta = pi swaps the two modes of every pair, so every difference flips sign.
    torch.testing.assert_close(
        model.logits(swapped, features),
        -model.logits(zero, features),
        atol=1e-5,
        rtol=0,
    )


def test_devices_do_not_interact():
    model = photonic_model()
    features = torch.rand(2, 3, 16)
    params = random_params(2, 2)
    reference = model.logits(params, features)
    changed = {name: value.clone() for name, value in params.items()}
    changed["angle"][1] += 0.7
    changed["pole"][1] -= 0.3
    out = model.logits(changed, features)
    torch.testing.assert_close(out[0], reference[0])
    assert not torch.allclose(out[1], reference[1])


def test_gradient_matches_finite_difference():
    model = PhotonicQSNN(4, 1.6, math.pi, torch.float64)
    features = torch.rand(1, 6, 16, dtype=torch.float64)
    labels = torch.randint(0, 4, (6,))
    params = {
        k: v.to(torch.float64).requires_grad_(True)
        for k, v in random_params(1, 4).items()
    }

    def loss_of(p):
        return torch.nn.functional.cross_entropy(model.logits(p, features)[0], labels)

    loss = loss_of(params)
    grads = torch.autograd.grad(loss, [params["pole"], params["angle"]])
    for group, grad, index in (
        ("pole", grads[0], (0, 2)),
        ("angle", grads[1], (0, 17)),
    ):
        step = 1e-5
        plus = {k: v.detach().clone() for k, v in params.items()}
        minus = {k: v.detach().clone() for k, v in params.items()}
        plus[group][index] += step
        minus[group][index] -= step
        numeric = (loss_of(plus) - loss_of(minus)) / (2 * step)
        assert abs(float(grad[index] - numeric)) < 1e-6 * max(1.0, abs(float(numeric)))


def test_config_values_reach_the_model():
    cfg = deepcopy(common.load_runtime_ready_config())
    cfg["model"].update(
        kind="qsnn_photonic", encoding_scale=1.25, observable_scale_w=2.5
    )
    model = build_model(cfg["model"], 16, 4, torch.float32)
    # Class name, not isinstance: other tests import the package under a second
    # module path, which makes two distinct PhotonicQSNN class objects.
    assert type(model).__name__ == "PhotonicQSNN"
    assert model.encoding_scale == 1.25 and model.observable_scale == 2.5
    cfg["model"].pop("encoding_scale")
    with pytest.raises(KeyError):
        build_model(cfg["model"], 16, 4, torch.float32)


@common.requires_mnist
def test_one_round_merlin_run_through_shared_runtime(tmp_path):
    original_cwd = Path.cwd()
    try:
        run_dir = run_from_project(
            common.PROJECT_DIR,
            [
                "--config",
                "configs/e1_slimqfl_merlin.json",
                "--epochs",
                "1",
                "--num-devices",
                "2",
                "--local-iterations",
                "1",
                "--outdir",
                str(tmp_path),
            ],
        )
    finally:
        os.chdir(original_cwd)
    status = json.loads((run_dir / "run_status.json").read_text())
    assert status["status"] == "COMPLETED"
    snapshot = json.loads((run_dir / "config_snapshot.json").read_text())
    assert snapshot["model"]["kind"] == "qsnn_photonic"
    metrics = json.loads((run_dir / "metrics.json").read_text())
    assert metrics["group_sizes"] == {"pole": 4, "angle": 36}
    assert len(metrics["history"]["test_accuracy"]) == 1  # one entry per round
