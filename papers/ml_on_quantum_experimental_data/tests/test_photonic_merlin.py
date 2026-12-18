"""Phase 04 MerLin adaptation: photonic generation of the S1 correlation data."""

import copy
import json
import math
from pathlib import Path

import merlin as ml
import numpy as np
import perceval as pcvl
import pytest
import torch
from lib import data, fermions, photonic_merlin

PAPER_DIR = Path(__file__).resolve().parents[1]


def _couplings(n: int, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).uniform(0, 2, (n, fermions.N_MODES - 1))


def test_layers_use_fock_space_with_six_photons():
    layers = photonic_merlin.measurement_layers()
    assert len(layers) == fermions.N_MODES  # identity + 11 matchings
    expected = math.comb(fermions.N_MODES + 5, 6)
    assert photonic_merlin.outcome_occupations().shape == (expected, fermions.N_MODES)
    assert np.all(photonic_merlin.outcome_occupations().sum(axis=1) == 6)
    probs = photonic_merlin.outcome_probabilities(
        photonic_merlin.givens_angles(_couplings(3)), 0
    )
    assert probs.shape == (3, expected)
    np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-10)


def test_noiseless_photonic_measurement_equals_fermionic_ed():
    """Bosonic one-body correlations reproduce C = Q Q^T exactly."""
    x = _couplings(8)
    measured = photonic_merlin.measure_correlation_batch(
        x, angle_error=0.0, shots=0, rng=np.random.default_rng(0)
    )
    np.testing.assert_allclose(
        measured.raw, fermions.exact_correlation_batch(x), atol=1e-10
    )


def test_one_body_occupations_ignore_photon_distinguishability():
    """Partial distinguishability (MerLin/Perceval source noise) leaves <n_i> unchanged."""
    x = _couplings(2, seed=3)
    angles = photonic_merlin.givens_angles(x)
    basis = fermions.measurement_settings()[3]
    occupations = []
    for indistinguishability in (1.0, 0.5):
        layer = ml.QuantumLayer(
            circuit=photonic_merlin.build_circuit(basis),
            input_parameters=["g"],
            input_state=photonic_merlin.INPUT_STATE,
            n_photons=6,
            measurement_strategy=ml.MeasurementStrategy.probs(
                computation_space=ml.ComputationSpace.FOCK
            ),
            noise=pcvl.NoiseModel(indistinguishability=indistinguishability),
            dtype=torch.float64,
        )
        with torch.no_grad():
            probs = layer(photonic_merlin.circuit_inputs(angles)).numpy()
        table = np.array([list(k) for k in layer.output_keys], dtype=float)
        occupations.append(probs @ table)
    np.testing.assert_allclose(occupations[0], occupations[1], atol=1e-8)


def test_angle_error_increases_raw_error_and_is_seeded():
    x = _couplings(6)
    exact = fermions.exact_correlation_batch(x)

    def run(angle_error, seed):
        return photonic_merlin.measure_correlation_batch(
            x, angle_error, 2000, np.random.default_rng(seed)
        )

    small, large = run(0.0, 1), run(0.2, 1)
    assert (
        fermions.correlation_rmse(large.raw, exact).mean()
        > fermions.correlation_rmse(small.raw, exact).mean()
    )
    np.testing.assert_array_equal(run(0.05, 7).raw, run(0.05, 7).raw)


def test_regression_dataset_routes_photonic_config(tmp_path):
    cfg = json.loads((PAPER_DIR / "configs/defaults.json").read_text())
    cfg = copy.deepcopy(cfg)
    reg = cfg["data"]["regression"]
    reg.update(
        n_train=4,
        n_validation=3,
        n_test=3,
        platform="photonic_merlin",
        photonic={"angle_error": 0.0, "shots": 0},
    )
    cfg["data"]["cache"] = False
    arrays, identity = data.regression_dataset(cfg, 0)
    assert identity["name"].endswith("s1_regression_photonic")
    assert identity["photonic_hardware"]["computation_space"] == "FOCK"
    assert identity["photonic_hardware"]["photon_number"] == 6
    np.testing.assert_allclose(
        arrays["c_train_raw"], arrays["c_train_exact"], atol=1e-10
    )


def test_photonic_config_requires_parameters():
    cfg = json.loads((PAPER_DIR / "configs/defaults.json").read_text())
    cfg["data"]["regression"]["platform"] = "photonic_merlin"
    with pytest.raises(KeyError):
        data.regression_dataset(cfg, 0)
