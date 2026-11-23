"""Checks of the MerLin dual-rail adaptation."""

from __future__ import annotations

import itertools
import json

import merlin as ml
import numpy as np
import pytest
import torch
from common import PROJECT_DIR, load_runtime_ready_config  # noqa: F401
from lib.models import build_model
from lib.photonic_merlin import DualRailMerlinModel, pure_state_amplitudes
from lib.quantum import density_from_bloch
from lib.runner import train_and_evaluate
from merlin.core import EncodingSpace, StateVector


def _bloch_states(count: int, seed: int, radius: float = 1.0) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    vectors = torch.randn(count, 3, generator=generator)
    return density_from_bloch(
        radius * vectors / torch.linalg.norm(vectors, dim=1, keepdim=True)
    )


def _bloch_of(density: torch.Tensor) -> torch.Tensor:
    return torch.stack(
        [
            2 * density[:, 0, 1].real,
            -2 * density[:, 0, 1].imag,
            (density[:, 0, 0] - density[:, 1, 1]).real,
        ],
        dim=1,
    )


def test_dual_rail_encoding_places_one_photon_per_rail_pair_with_qubit_zero_first():
    """The outcome bookkeeping assumes rail 2k + bit and qubit 0 as the leading bit."""
    n_photons, n_modes = 3, 6
    one_hot = torch.zeros(1, 8, dtype=torch.complex64)
    one_hot[0, 0b011] = 1.0  # qubit 0 = 0, qubit 1 = 1, qubit 2 = 1
    state = StateVector.from_tensor(
        one_hot, encoding=EncodingSpace.DUAL_RAIL, n_modes=n_modes, n_photons=n_photons
    )
    dense = state.to_dense().reshape(-1)
    basis = [tuple(key) for key in state.basis]
    occupied = [basis[i] for i in torch.nonzero(dense.abs() > 0.5).flatten().tolist()]
    assert occupied == [(1, 0, 0, 1, 0, 1)]


@pytest.mark.parametrize("layers", [1, 2, 3])
def test_model_uses_L_plus_one_photons_fock_space_and_registers_parameters(layers):
    torch.manual_seed(0)
    model = DualRailMerlinModel(layers, torch.float32)
    assert model.n_photons == layers + 1 and model.n_modes == 2 * (layers + 1)
    assert model.n_photons >= 2
    assert (
        model.circuit.measurement_strategy.computation_space == ml.ComputationSpace.FOCK
    )
    # 12 phases per 4-mode MZI mesh and 3 readout parameters.
    assert model.parameter_count() == 12 * layers + 3
    output = model(_bloch_states(7, 1))
    assert output.shape == (7,)
    output.sum().backward()
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all()
        for p in model.parameters()
        if p.requires_grad
    )


def test_success_probability_is_a_probability_and_outcomes_are_not_renormalized():
    torch.manual_seed(1)
    model = DualRailMerlinModel(2, torch.float32)
    with torch.no_grad():
        success = model.success_probability(_bloch_states(50, 2))
    assert (success > 0).all() and (success < 1).all()


def test_output_is_a_polynomial_of_degree_at_most_L_in_the_bloch_vector():
    """The key structural property of the paper's model, preserved by the mapping."""
    torch.manual_seed(2)
    layers = 2
    model = DualRailMerlinModel(layers, torch.float32)
    states = _bloch_states(400, 3)
    with torch.no_grad():
        outputs = model(states).numpy().astype(np.float64)
    bloch = _bloch_of(states)

    def monomials(degree):
        columns = [torch.ones(len(bloch))]
        for d in range(1, degree + 1):
            for combo in itertools.combinations_with_replacement(range(3), d):
                columns.append(torch.prod(bloch[:, list(combo)], dim=1))
        return torch.stack(columns, dim=1).numpy().astype(np.float64)

    def residual(degree):
        design = monomials(degree)
        coefficients, *_ = np.linalg.lstsq(design, outputs, rcond=None)
        return np.abs(design @ coefficients - outputs).max()

    assert residual(layers) < 1e-5
    assert residual(1) > 1e-4  # a lower degree cannot fit: the degree is really L


def test_mixed_input_states_are_rejected():
    model = DualRailMerlinModel(1, torch.float32)
    mixed = _bloch_states(3, 4, radius=0.5)
    with pytest.raises(ValueError, match="pure input states only"):
        model(mixed)


def test_pure_state_amplitudes_reproduce_the_density_matrix():
    states = _bloch_states(10, 5)
    amplitudes = pure_state_amplitudes(states)
    rebuilt = amplitudes[:, :, None] * amplitudes[:, None, :].conj()
    assert torch.allclose(rebuilt, states, atol=1e-5)


def test_same_seed_gives_the_same_parameters_and_outputs():
    states = _bloch_states(5, 6)
    outputs = []
    for _ in range(2):
        torch.manual_seed(3)
        model = DualRailMerlinModel(2, torch.float32)
        with torch.no_grad():
            outputs.append(model(states))
    assert torch.equal(outputs[0], outputs[1])


def test_factory_builds_the_adaptation_and_rejects_unsupported_settings():
    cfg = load_runtime_ready_config()
    cfg["model"].update({"name": "merlin_dual_rail", "layers": 2})
    dtype = torch.float32
    assert isinstance(build_model(cfg, 2, dtype), DualRailMerlinModel)
    with pytest.raises(ValueError, match="single-qubit"):
        build_model(cfg, 4, dtype)
    cfg["model"]["initial_state"] = "plus"
    with pytest.raises(ValueError, match="rail 0"):
        build_model(cfg, 2, dtype)


def test_tiny_run_records_the_hardware_aware_fields(tmp_path):
    cfg = load_runtime_ready_config()
    cfg["training"]["epochs"] = 2
    cfg["dataset"].update(
        {"task": "bloch_abs_z", "train_size": 32, "val_size": 16, "test_size": 16}
    )
    cfg["model"].update({"name": "merlin_dual_rail", "layers": 2})
    train_and_evaluate(cfg, tmp_path)
    metrics = json.loads((tmp_path / "metrics.json").read_text())
    photonic = metrics["photonic"]
    assert photonic["photon_number"] == 3 and photonic["modes"] == 6
    assert 0.0 < photonic["test_success_probability"]["mean"] < 1.0
    for field in (
        "computation_space",
        "detector_model",
        "input_state",
        "encoding",
        "postselection",
        "simulator",
    ):
        assert photonic[field]
    status = json.loads((tmp_path / "run_status.json").read_text())
    assert status["status"] == "COMPLETED"


def test_report_trend_verdict_compares_the_jump_with_the_seed_spread():
    from utils.report_photonic import trend_verdict

    rows = [
        {"label": "L1", "photonic_mean": 0.50, "photonic_std": 0.03},
        {"label": "L2", "photonic_mean": 0.55, "photonic_std": 0.09},
        {"label": "L3", "photonic_mean": 0.90, "photonic_std": 0.02},
    ]
    # +0.05 is smaller than the larger standard deviation (0.09): not a resolved jump.
    assert "NOT preserved" in trend_verdict(rows, "L2")
    # +0.35 exceeds the larger standard deviation (0.09): a resolved jump.
    assert "NOT preserved" not in trend_verdict(rows, "L3")
