from __future__ import annotations

import numpy as np
import pytest
from common import REPO_ROOT, load_runtime_ready_config
from lib.data import load_dataset
from lib.hpo import StudySpec, run_study
from lib.kernels import KernelSpec
from lib.runner import resolve_seeds

DATA_ROOT = REPO_ROOT / "data"


@pytest.fixture(scope="module")
def settings():
    cfg = load_runtime_ready_config()
    hpo_cfg = dict(cfg["hpo"])
    hpo_cfg["n_trials"] = 4
    return hpo_cfg, resolve_seeds(cfg["seeds"])


def _dataset(family, variable):
    return load_dataset(
        {"family": family, "variable": variable, "generation_seed": 0}, DATA_ROOT, 42
    )


def test_regression_study_is_reproducible(settings):
    hpo_cfg, seeds = settings
    spec = StudySpec(
        _dataset("friedman", 5),
        "SeparableRx",
        1,
        5,
        KernelSpec("PQK", "gaussian", "XYZ1"),
        "KRR",
    )
    first, gram = run_study(spec, hpo_cfg, seeds, "cpu", "test")
    second, _ = run_study(spec, hpo_cfg, seeds, "cpu", "test")
    assert first["cv_objective"] == second["cv_objective"]
    assert first["mse_test"] == second["mse_test"]
    assert gram.shape == (240, 240)
    assert first["num_qubits"] == 5 and first["num_layers"] == 1
    # Paper Eq. (9): w_e = f_max - f_min, with f_min in [-pi/2, 0), f_max in (0, pi/2].
    assert 0.0 < first["feature_width"] <= np.pi
    assert first["param_min_range"] <= 0.0 <= first["param_max_range"]
    assert first["mse_test"] >= 0.0 and first["mse_raw_units_test"] >= 0.0


def test_classification_study_reports_roc_auc(settings):
    hpo_cfg, seeds = settings
    spec = StudySpec(
        _dataset("two_curves_diff", 2), "ZFeatureMap", 1, 4, KernelSpec("FQK"), "SVC"
    )
    row, _ = run_study(spec, hpo_cfg, seeds, "cpu", "test")
    for key in ("roc_auc_train", "roc_auc_test", "roc_auc_from_labels_test"):
        assert 0.0 <= row[key] <= 1.0
    # The CV objective is a ROC-AUC, maximized.
    assert 0.0 <= row["cv_objective"] <= 1.0
    assert "param_C" in row and "param_alpha" not in row


def test_arccos_circuit_uses_the_unit_feature_range(settings):
    hpo_cfg, seeds = settings
    spec = StudySpec(
        _dataset("friedman", 5), "ChebyshevPQC", 1, 5, KernelSpec("FQK"), "KRR"
    )
    row, _ = run_study(spec, hpo_cfg, seeds, "cpu", "test")
    # Paper footnote 4: f_min in [-1, 0), f_max in (0, 1] for ChebyshevPQC.
    assert -1.0 <= row["param_min_range"] <= 0.0 <= row["param_max_range"] <= 1.0


def test_architecture_tuned_study_samples_qubits_and_layers(settings):
    hpo_cfg, seeds = settings
    spec = StudySpec(
        _dataset("two_curves_diff", 2),
        "SeparableRx",
        None,
        None,
        KernelSpec("FQK"),
        "SVC",
        tune_architecture=True,
    )
    row, _ = run_study(spec, hpo_cfg, seeds, "cpu", "test")
    # Paper Sec. 4.2: n_qubits is a multiple of the 4 features, at most 15.
    assert row["num_qubits"] in (4, 8, 12)
    assert 1 <= row["num_layers"] <= 8
    assert "param_num_qubits" in row and "param_num_layers" in row


def test_architecture_tuned_photonic_study_samples_photons_and_layers(settings):
    hpo_cfg, seeds = settings
    spec = StudySpec(
        _dataset("two_curves_diff", 2),
        "PhotonicMesh",
        None,
        5,
        KernelSpec("PQK", "gaussian", "C12"),
        "SVC",
        tune_architecture=True,
    )
    without_cap = dict(hpo_cfg)
    with pytest.raises(ValueError, match="max_photons"):
        run_study(spec, without_cap, seeds, "cpu", "test")

    photonic_cfg = dict(
        hpo_cfg, architecture={**hpo_cfg["architecture"], "max_photons": 5}
    )
    row, _ = run_study(spec, photonic_cfg, seeds, "cpu", "test")
    # Four features use five modes; the photon number is sampled in 2..5.
    assert row["num_qubits"] == 5
    assert 2 <= row["num_photons"] <= 5
    assert 1 <= row["num_layers"] <= 8
    assert row["num_photons"] == row["param_num_photons"]
    assert "param_num_qubits" not in row


def test_classical_baseline_needs_no_circuit(settings):
    hpo_cfg, seeds = settings
    spec = StudySpec(
        _dataset("friedman", 5),
        None,
        None,
        None,
        KernelSpec("classical", "gaussian"),
        "SVR",
    )
    row, _ = run_study(spec, hpo_cfg, seeds, "cpu", "test")
    assert row["circuit"] is None and row["kernel"] == "classical"
    assert "param_outer_gamma" in row
