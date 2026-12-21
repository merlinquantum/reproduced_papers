"""Checks of the Phase 4 MerLin photonic adaptation (``lib/merlin_sensors.py``)."""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pytest
import torch

merlin = pytest.importorskip("merlin")

from lib.merlin_sensors import MerlinSensor  # noqa: E402
from lib.qubit_sensors import build_sensor  # noqa: E402

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
warnings.filterwarnings("ignore", category=UserWarning)


def _sensor(num_layers=3, space="fock", seed=0, **kwargs):
    return MerlinSensor(
        num_modes=4,
        input_state=[1, 0, 1, 0],
        sensing_modes=[0, 2],
        num_layers=num_layers,
        num_shots=4,
        input_dim=2,
        num_classes=4,
        computation_space=space,
        generator=np.random.default_rng(seed),
        **kwargs,
    )


def test_angle_encoding_phase_is_raw_input():
    """merlin 0.4.1: a single-mode angle encoding applies phase = input, whatever ``scale``."""
    for scale in (1.0, 2.0):
        builder = merlin.CircuitBuilder(n_modes=2)
        builder.add_superpositions(trainable=False)
        builder.add_angle_encoding(modes=[0], name="u_", scale=scale)
        builder.add_superpositions(trainable=False)
        layer = merlin.QuantumLayer(
            input_size=1,
            builder=builder,
            input_state=[1, 0],
            n_photons=1,
            measurement_strategy=merlin.MeasurementStrategy.probs(
                computation_space=merlin.ComputationSpace.FOCK
            ),
            dtype=torch.float64,
        )
        phase = torch.tensor([[0.0], [0.4], [1.3]], dtype=torch.float64)
        # BS.Rx - PS(phase) - BS.Rx: P(photon leaves mode 0) = sin^2(phase / 2)
        expected = torch.sin(phase[:, 0] / 2) ** 2
        torch.testing.assert_close(layer(phase)[:, 0], expected)


def test_encoded_phases_repeat_2u_per_layer_in_call_order():
    model = _sensor(num_layers=3)
    u = torch.tensor([[0.1, 0.7]], dtype=torch.float64)
    expected = torch.tensor([[0.2, 1.4, 0.2, 1.4, 0.2, 1.4]], dtype=torch.float64)
    torch.testing.assert_close(model.encoded_phases(u), expected)
    names = [
        p.name
        for p in model.quantum.circuit.get_parameters(all_params=True)
        if p.name.startswith("sense")
    ]
    assert names == [
        f"sense{layer}_{2 * layer + k + 1}" for layer in range(3) for k in range(2)
    ]


def test_fock_space_outputs_all_two_photon_patterns():
    model = _sensor(space="fock")
    assert len(model.quantum.output_keys) == 10  # C(4 + 2 - 1, 2), no postselection
    probs = model.joint_probabilities(torch.rand(5, 2, dtype=torch.float64))
    assert probs.shape == (5, 10)
    torch.testing.assert_close(probs.sum(dim=1), torch.ones(5, dtype=torch.float64))
    assert len(_sensor(space="unbunched").quantum.output_keys) == 6


def test_forward_shapes_and_gradients_reach_meshes():
    model = _sensor()
    logits = model(torch.rand(7, 2, dtype=torch.float64))
    assert logits.shape == (7, 4)
    logits.sum().backward()
    quantum_grads = [p.grad for p in model.quantum.parameters() if p.requires_grad]
    assert quantum_grads and all(g is not None for g in quantum_grads)
    assert sum(g.abs().sum().item() for g in quantum_grads) > 0


def test_signal_changes_the_outcome_distribution():
    model = _sensor()
    u = torch.tensor([[0.1, 0.2], [0.9, -0.4]], dtype=torch.float64)
    probs = model.joint_probabilities(u)
    assert (probs[0] - probs[1]).abs().max() > 1e-3


def test_seeded_initialization_is_deterministic():
    first, second = _sensor(seed=3), _sensor(seed=3)
    for a, b in zip(first.quantum.parameters(), second.quantum.parameters()):
        torch.testing.assert_close(a, b)
    different = _sensor(seed=4)
    assert any(
        not torch.equal(a, b)
        for a, b in zip(first.quantum.parameters(), different.quantum.parameters())
    )


def test_single_photon_is_rejected():
    with pytest.raises(ValueError, match="two photons"):
        MerlinSensor(4, [1, 0, 0, 0], [0, 2], 2, 1, 2, 2, "fock")


@pytest.mark.parametrize(
    "name",
    [
        "fig3_logspirals_binary_merlin",
        "fig3_logspirals_binary_qs_merlin",
        "fig3_logspirals_4class_merlin",
        "fig3_logspirals_4class_qs_merlin",
    ],
)
def test_configs_reach_the_model(name):
    model_cfg = json.loads((CONFIGS / f"{name}.json").read_text())["model"]
    model = build_sensor(model_cfg, 2, 4, np.random.default_rng(0))
    assert isinstance(model, MerlinSensor)
    assert model.num_layers == model_cfg["num_layers"]
    assert model.num_shots == model_cfg["num_shots"]
    assert model.computation_space == "fock"
    assert len(model.quantum.output_keys) == 10


def _two_photon_layer(space, layer_seed, torch_seed):
    torch.manual_seed(torch_seed)
    builder = merlin.CircuitBuilder(n_modes=4)
    builder.add_entangling_layer(name="U0", seed=layer_seed)
    builder.add_angle_encoding(modes=[0, 2], name="s")
    builder.add_entangling_layer(name="U1", seed=layer_seed)
    return merlin.QuantumLayer(
        input_size=2,
        builder=builder,
        input_state=[1, 0, 1, 0],
        n_photons=2,
        measurement_strategy=merlin.MeasurementStrategy.probs(computation_space=space),
        dtype=torch.float64,
    )


def _flat_parameters(layer):
    return torch.cat([p.detach().flatten() for p in layer.parameters()])


def test_entangling_layer_seed_does_not_set_phases():
    """merlin 0.4.2: mesh phases follow the global torch RNG, not ``seed`` (MerLin feedback item)."""
    fock = merlin.ComputationSpace.FOCK
    reference = _flat_parameters(_two_photon_layer(fock, 7, 0))
    assert not torch.equal(reference, _flat_parameters(_two_photon_layer(fock, 7, 1)))
    assert torch.equal(reference, _flat_parameters(_two_photon_layer(fock, 8, 0)))


def test_unbunched_space_renormalizes_away_bunched_mass():
    """UNBUNCHED sums to 1 although FOCK puts >10 % on bunched outcomes (MerLin feedback item)."""
    x = torch.rand(
        5, 2, dtype=torch.float64, generator=torch.Generator().manual_seed(0)
    )
    fock_layer = _two_photon_layer(merlin.ComputationSpace.FOCK, 7, 0)
    fock = fock_layer(x)
    bunched = [i for i, key in enumerate(fock_layer.output_keys) if max(key) > 1]
    assert torch.all(fock[:, bunched].sum(dim=1) > 0.1)
    unbunched = _two_photon_layer(merlin.ComputationSpace.UNBUNCHED, 7, 0)(x)
    torch.testing.assert_close(unbunched.sum(dim=1), torch.ones(5, dtype=torch.float64))
