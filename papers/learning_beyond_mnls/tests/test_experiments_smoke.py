"""Run every experiment's smoke config through ``train_and_evaluate``."""

from __future__ import annotations

import json

import pytest
from common import PROJECT_DIR, load_runtime_ready_config
from learning_beyond_mnls.lib import runner as paper_runner

from runtime_lib.config import deep_update

SMOKE_CONFIGS = sorted((PROJECT_DIR / "configs").glob("*_smoke.json"))


def test_there_is_a_smoke_config_per_experiment():
    from learning_beyond_mnls.lib.runner import EXPERIMENTS

    assert {p.name.removesuffix("_smoke.json") for p in SMOKE_CONFIGS} == set(
        EXPERIMENTS
    )


@pytest.mark.parametrize("config_path", SMOKE_CONFIGS, ids=lambda p: p.stem)
def test_smoke_config_completes(config_path, tmp_path):
    cfg = deep_update(load_runtime_ready_config(), json.loads(config_path.read_text()))
    run_dir = tmp_path / "run"
    paper_runner.train_and_evaluate(cfg, run_dir)
    status = json.loads((run_dir / "run_status.json").read_text())
    assert status["status"] == "COMPLETED", status["error"]
    metrics = json.loads((run_dir / "metrics.json").read_text())
    records = json.loads((run_dir / "records.json").read_text())
    assert metrics["n_records"] == len(records) > 0


def test_failed_run_records_status(tmp_path):
    cfg = load_runtime_ready_config()
    cfg["params"]["e3_kernel_concentration"] = {"M_list": [5]}  # missing keys
    with pytest.raises(KeyError):
        paper_runner.train_and_evaluate(cfg, tmp_path / "run")
    status = json.loads((tmp_path / "run" / "run_status.json").read_text())
    assert status["status"] == "FAILED" and status["error"]["type"] == "KeyError"


@pytest.mark.parametrize("p,include_constant", [(10, False), (50, False), (6, True)])
def test_thm8_constant_is_finite_and_e35_holds(p, include_constant):
    import numpy as np
    from learning_beyond_mnls.lib import analysis, data, experiments, linear_models

    omegas = data.integer_spectrum(1, p=p)
    info = experiments.thm8_constant(
        np.random.default_rng(0), omegas, include_constant, 3
    )
    assert np.isfinite(info["c"]) and np.isfinite(info["c_equispaced"])
    # E35 for an interpolating model beta_MNLS + u, u in the null space of Phi.
    rng = np.random.default_rng(1)
    X = data.sample_inputs(rng, 5, 1)
    Phi = data.fourier_features(X, omegas, include_constant)
    y = rng.uniform(-1, 1, 5)
    beta = linear_models.mnls_weights(Phi, y)
    rows = linear_models.row_space_basis(Phi)
    u = rng.standard_normal(Phi.shape[1])
    u -= rows @ (rows.T @ u)
    sup = analysis.estimate_sup_abs(omegas, u, include_constant, 512, 3)["refined_max"]
    assert np.linalg.norm(beta + u) - np.linalg.norm(beta) <= info["c"] * sup * (
        1 + 1e-9
    )
