"""Phase 04 MerLin adaptation: interferometer states, photonic descriptors, runner wiring."""

from __future__ import annotations

import json
import math
from copy import deepcopy

import numpy as np
import pytest
import torch
from common import PROJECT_DIR, load_project_defaults
from lib import photonic_merlin as pm
from lib.runner import PHOTONIC_BACKEND, train_and_evaluate

from runtime_lib.config import deep_update, load_config

GEOMETRIES = [(4, 2), (8, 3)]


def _unitary_from_circuit(template, n_modes, layers, phases):
    circuit, _ = pm.build_photonic_circuit(template, n_modes, layers)
    values = dict(zip(sorted(p.name for p in circuit.get_parameters()), phases))
    for parameter in circuit.get_parameters():
        parameter.set_value(float(values[parameter.name]))
    return torch.tensor(np.array(circuit.compute_unitary()), dtype=torch.complex128)


@pytest.mark.parametrize("n_modes,n_photons", GEOMETRIES)
def test_fock_keys_match_dimension_and_merlin_order(n_modes, n_photons):
    keys = pm.fock_keys(n_modes, n_photons)
    assert len(keys) == pm.fock_dimension(n_modes, n_photons) == len(set(keys))
    # _interferometer_layer raises if MerLin's FOCK order differs from fock_keys.
    layer, _, _ = pm._interferometer_layer(
        "brick_mzi", n_modes, n_photons, 1, torch.float64, "cpu"
    )
    assert layer.output_size == len(keys)


def test_layer_uses_fock_amplitudes_and_no_trainable_parameters():
    layer, n_parameters, _ = pm._interferometer_layer(
        "brick_mzi", 4, 2, 2, torch.float64, "cpu"
    )
    assert layer.measurement_strategy.computation_space.name == "FOCK"
    assert sum(p.numel() for p in layer.parameters() if p.requires_grad) == 0
    states = pm.interferometer_states(
        "brick_mzi", 4, 2, 2, torch.rand(3, n_parameters, dtype=torch.float64)
    )
    assert states.dtype == torch.complex128 and states.shape == (3, 10)


@pytest.mark.parametrize("template", ["brick_mzi", "brick_bsps", "butterfly_mzi"])
@pytest.mark.parametrize("n_modes,n_photons", [(4, 2), (8, 3)])
def test_merlin_amplitudes_equal_permanents_of_circuit_unitary(
    template, n_modes, n_photons
):
    layers = 3
    _, n_parameters, _ = pm._interferometer_layer(
        template, n_modes, n_photons, layers, torch.float64, "cpu"
    )
    phases = (
        torch.rand(
            4,
            n_parameters,
            dtype=torch.float64,
            generator=torch.Generator().manual_seed(3),
        )
        * 2
        * math.pi
    )
    merlin_states = pm.interferometer_states(
        template, n_modes, n_photons, layers, phases
    )
    unitaries = torch.stack(
        [
            _unitary_from_circuit(template, n_modes, layers, row.tolist())
            for row in phases
        ]
    )
    permanent_states = pm.fock_amplitudes_from_unitaries(
        unitaries, pm.spread_input_state(n_modes, n_photons), n_photons
    )
    torch.testing.assert_close(merlin_states, permanent_states, atol=1e-10, rtol=0)


def test_parameter_and_element_counts():
    circuit, elements = pm.build_photonic_circuit("brick_mzi", 8, 8)
    assert (
        elements == 4 * 4 + 3 * 4 and len(circuit.get_parameters()) == 2 * elements + 8
    )
    circuit, elements = pm.build_photonic_circuit("brick_bsps", 8, 8)
    assert len(circuit.get_parameters()) == elements + 8
    circuit, elements = pm.build_photonic_circuit("butterfly_mzi", 8, 3)
    assert elements == 12 and len(circuit.get_parameters()) == 2 * 12 + 8


def test_butterfly_column_couples_modes_at_its_stride():
    assert pm.butterfly_pairs(8, 1) == [(0, 2), (1, 3), (4, 6), (5, 7)]
    unitary = _unitary_from_circuit(
        "butterfly_mzi", 4, 1, [0.4, 1.3, 0.7, 0.2, 0, 0, 0, 0]
    ).abs()
    assert unitary[0, 1] > 1e-6 and unitary[0, 2] < 1e-12  # stride 1 in column 0
    circuit, _ = pm.build_photonic_circuit("butterfly_mzi", 4, 2)
    n_phases = len(circuit.get_parameters())
    phases = [0.4, 1.3, 0.7, 0.2, 0.9, 1.7, 0.3, 2.1] + [0.0] * (n_phases - 8)
    full = _unitary_from_circuit("butterfly_mzi", 4, 2, phases).abs()
    assert torch.all(full > 1e-6)  # strides 1 then 2 connect every mode pair


def test_butterfly_rejects_non_power_of_two():
    with pytest.raises(ValueError, match="power-of-two"):
        pm.build_photonic_circuit("butterfly_mzi", 6, 1)


def test_phase_template_only_changes_global_phase():
    states = pm.interferometer_states(
        "phase", 4, 2, None, torch.rand(5, 4, dtype=torch.float64) * 6
    )
    overlaps = (states[0].conj() * states).sum(dim=1).abs()
    torch.testing.assert_close(overlaps, torch.ones(5, dtype=torch.float64))
    q = pm.mode_entangling_capability(states, 4, 2)
    torch.testing.assert_close(
        q, torch.zeros(5, dtype=torch.float64), atol=1e-12, rtol=0
    )


def test_mode_entanglement_and_one_body_purity_analytic_values():
    keys = pm.fock_keys(2, 2)  # (2,0), (1,1), (0,2)
    hom = torch.zeros(1, 3, dtype=torch.complex128)
    hom[0, keys.index((2, 0))] = 1 / math.sqrt(2)
    hom[0, keys.index((0, 2))] = -1 / math.sqrt(2)
    # Each mode holds 0 or 2 photons with probability 1/2: purity 1/2, Q = 3/2 * 1/2.
    assert pm.mode_entangling_capability(hom, 2, 2).item() == pytest.approx(0.75)
    assert pm.one_body_purity(hom, 2, 2).item() == pytest.approx(0.5)
    coherent_pair = torch.zeros(1, 3, dtype=torch.complex128)
    coherent_pair[0] = torch.tensor(
        [0.5, 1 / math.sqrt(2), 0.5], dtype=torch.complex128
    )
    # (a0+ + a1+)^2 / 2 |0> : both photons in one superposed mode -> pure 1-RDM.
    assert pm.one_body_purity(coherent_pair, 2, 2).item() == pytest.approx(1.0)
    assert pm.bunching_probability(coherent_pair, 2, 2).item() == pytest.approx(0.5)


@pytest.mark.parametrize("template", ["brick_mzi", "butterfly_mzi"])
def test_one_body_purity_is_invariant_under_interferometers(template):
    _, n_parameters, _ = pm._interferometer_layer(
        template, 8, 3, 4, torch.float64, "cpu"
    )
    states = pm.interferometer_states(
        template, 8, 3, 4, torch.rand(20, n_parameters, dtype=torch.float64) * 6.3
    )
    purity = pm.one_body_purity(states, 8, 3)
    torch.testing.assert_close(
        purity, torch.full_like(purity, 1 / 3), atol=1e-10, rtol=0
    )
    haar = pm.haar_fock_states(
        pm.fock_dimension(8, 3), 20, torch.Generator().manual_seed(0), torch.float64
    )
    assert torch.all((pm.one_body_purity(haar, 8, 3) - 1 / 3).abs() > 1e-3)


def test_haar_unitaries_are_unitary_and_lo_haar_states_normalised():
    unitaries = pm.haar_unitaries(6, 4, torch.Generator().manual_seed(1), torch.float64)
    identity = torch.eye(4, dtype=torch.complex128).expand(6, 4, 4)
    torch.testing.assert_close(unitaries @ unitaries.conj().transpose(1, 2), identity)
    states = pm.fock_amplitudes_from_unitaries(unitaries, [1, 0, 1, 0], 2)
    torch.testing.assert_close(
        (states.abs() ** 2).sum(dim=1), torch.ones(6, dtype=torch.float64)
    )


@pytest.mark.parametrize(
    "template,layers", [("brick_bsps", 2), ("lo_haar", None), ("fock_haar", None)]
)
def test_sampling_is_deterministic_per_grid_point(template, layers):
    spec = pm.PhotonicSpec(template, 4, 2, layers, 20, 0)
    first = pm.sample_photonic_instance(
        spec, (0.0, 2 * math.pi), torch.float64, "cpu"
    ).states
    second = pm.sample_photonic_instance(
        spec, (0.0, 2 * math.pi), torch.float64, "cpu"
    ).states
    torch.testing.assert_close(first, second, atol=0, rtol=0)
    other = pm.sample_photonic_instance(
        pm.PhotonicSpec(template, 4, 2, layers, 20, 1),
        (0.0, 2 * math.pi),
        torch.float64,
        "cpu",
    ).states
    assert not torch.allclose(first, other)


def test_spread_input_state_and_grid_validation():
    assert pm.spread_input_state(8, 4) == [1, 0, 1, 0, 1, 0, 1, 0]
    assert pm.spread_input_state(8, 3) == [1, 0, 1, 0, 0, 1, 0, 0]
    with pytest.raises(ValueError):
        pm.spread_input_state(2, 3)
    cfg = {
        "photonic": {"templates": ["nope"], "geometries": [[4, 2]], "layers": [1]},
        "descriptors": {"n_sample_pairs": [10], "seeds": [0]},
    }
    with pytest.raises(ValueError, match="unknown photonic templates"):
        pm.photonic_grid_specs(cfg)


def test_runner_photonic_smoke_config_writes_backend_metrics(tmp_path):
    cfg = deep_update(
        deepcopy(load_project_defaults()),
        load_config(PROJECT_DIR / "configs" / "p0_photonic_smoke_merlin.json"),
    )
    cfg["descriptors"]["n_sample_pairs"] = [30]
    cfg["photonic"]["templates"] = ["phase", "brick_mzi", "lo_haar", "fock_haar"]
    from runtime_lib.dtypes import resolve_config_dtypes

    cfg = resolve_config_dtypes(cfg)
    assert cfg["backend"] == PHOTONIC_BACKEND
    train_and_evaluate(cfg, tmp_path)
    metrics = json.loads((tmp_path / "metrics.json").read_text())
    status = json.loads((tmp_path / "run_status.json").read_text())
    assert status["status"] == "COMPLETED" and metrics["backend"] == PHOTONIC_BACKEND
    by_template = {entry["circuit"]: entry for entry in metrics["summary"]}
    assert set(by_template) == {"phase", "brick_mzi", "lo_haar", "fock_haar"}
    assert by_template["phase"]["mode_entangling_capability_mean"] == pytest.approx(
        0.0, abs=1e-12
    )
    assert by_template["brick_mzi"]["one_body_purity_mean"] == pytest.approx(
        0.5, abs=1e-10
    )
    assert by_template["brick_mzi"]["n_two_mode_elements"] == 2
    assert all(record["max_norm_error"] < 1e-10 for record in metrics["records"])
