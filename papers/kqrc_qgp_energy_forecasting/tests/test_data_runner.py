"""GoiEner loader, declared selection rules, data-loader batch and end-to-end runs."""

from __future__ import annotations

import json
from copy import deepcopy

import numpy as np
import pytest
from common import PROJECT_DIR, load_runtime_ready_config
from kqrc_qgp_energy_forecasting.lib import data, runner

from runtime_lib.config import load_config


@pytest.fixture(scope="module")
def cfg():
    return load_runtime_ready_config()


@pytest.fixture(scope="module")
def smart_meter(cfg):
    return data.load_smart_meter(cfg)


def test_loader_window_and_exclusion(cfg, smart_meter):
    assert smart_meter.values.shape == (1488, 103)
    assert smart_meter.timestamps[0] == "2017-12-01 01:00:00"
    assert smart_meter.timestamps[-1] == "2018-02-01 00:00:00"
    assert smart_meter.values.mean(0).min() >= cfg["dataset"]["min_mean_kwh"]
    assert len(set(smart_meter.ids)) == 103


def test_correlated_subset_uses_selection_period_only(cfg, smart_meter):
    index = data.paper_index_map(smart_meter, cfg["dataset"])
    assert sorted(index) == list(range(1, 16)) and len(set(index.values())) == 15
    altered = data.SmartMeterData(
        smart_meter.timestamps,
        np.where(
            np.arange(1488)[:, None]
            > smart_meter.index_of(cfg["dataset"]["selection_end"]),
            0.0,
            smart_meter.values,
        ),
        smart_meter.ids,
        "altered",
    )
    assert data.paper_index_map(altered, cfg["dataset"]) == index


def test_windows_and_scaler(cfg, smart_meter):
    window = data.forecast_windows(smart_meter, cfg["protocol"])[0]
    assert smart_meter.timestamps[window.start] == "2018-01-08 01:00:00"
    assert (
        window.train.stop - window.train.start == 15
        and window.test.stop - window.test.start == 5
    )
    scaler = data.MinMaxScaler.fit(smart_meter.values[window.train])
    assert np.allclose(
        scaler.inverse(scaler.transform(smart_meter.values)), smart_meter.values
    )


def test_build_dataloader_batch_shape(cfg):
    batch = next(iter(data.build_dataloader(cfg, "train")))
    assert batch[0].shape == (14, 5) and batch[1].shape == (14, 5)
    test_batch = next(iter(data.build_dataloader(cfg, "test")))
    assert test_batch[0].shape == (5, 5)


def _run(cfg, tmp_path):
    run_dir = tmp_path / "run"
    runner.train_and_evaluate(cfg, run_dir)
    status = json.loads((run_dir / "run_status.json").read_text())
    metrics = json.loads((run_dir / "metrics.json").read_text())
    records = json.loads((run_dir / "records.json").read_text())
    return status, metrics, records


def test_defaults_run_end_to_end(cfg, tmp_path):
    status, metrics, records = _run(deepcopy(cfg), tmp_path)
    assert status["status"] == "COMPLETED" and metrics["experiment"] == "qgp_groups"
    assert {r["model"] for r in records} == {"qgp", "gp_rbf", "persistence"}
    qgp_info = next(r["info"] for r in records if r["model"] == "qgp" and r["info"])
    assert qgp_info["theta_grad_max_abs"] < 1e-8


def test_direct_gp_strategy_matches_recursive_at_one_hour_and_ignores_test_hours(
    cfg, tmp_path
):
    recursive = _run(deepcopy(cfg), tmp_path / "recursive")[2]
    direct_cfg = deepcopy(cfg)
    direct_cfg["params"]["qgp_groups"]["strategy"] = "direct"
    status, _, direct = _run(direct_cfg, tmp_path / "direct")
    assert status["status"] == "COMPLETED"

    def qgp_rows(rows):
        return [r for r in rows if r["model"] == "qgp"]

    # h = 1 uses the same training pairs in both strategies, and the QGP kernel does not
    # depend on the (differently seeded) theta, so the first forecast hour must agree.
    for a, b in zip(qgp_rows(recursive), qgp_rows(direct), strict=True):
        assert a["prediction_kwh"][0] == pytest.approx(b["prediction_kwh"][0], abs=1e-9)
        assert a["prediction_kwh"][1:] != pytest.approx(b["prediction_kwh"][1:])
    info = next(r["info"] for r in qgp_rows(direct) if r["info"])
    assert info["strategy"] == "direct" and len(info["per_horizon_nll"]) == 5

    smart_meter = data.load_smart_meter(direct_cfg)
    window = data.forecast_windows(smart_meter, direct_cfg["protocol"])[0]
    values = smart_meter.values.copy()
    values[window.test] = 99.0  # corrupt every forecast hour
    corrupted = data.SmartMeterData(
        smart_meter.timestamps, values, smart_meter.ids, "corrupted"
    )
    from kqrc_qgp_energy_forecasting.lib import experiments

    _, rows = experiments.qgp_groups(direct_cfg, 42, "cpu", corrupted)
    for a, b in zip(direct, rows, strict=True):
        assert a["prediction_kwh"] == pytest.approx(b["prediction_kwh"])


@pytest.mark.parametrize(
    "config",
    [
        "smoke.json",
        "e4_kqrc_scaling_smoke.json",
        "e3_pkqrc_merlin_smoke.json",
        "e5_pqgp_merlin_smoke.json",
        "e3_controls_classical_smoke.json",
    ],
)
def test_kqrc_smoke_configs_run(config, tmp_path):
    cfg = load_config(PROJECT_DIR / "configs" / "defaults.json")
    overlay = json.loads((PROJECT_DIR / "configs" / config).read_text())

    def merge(base, extra):
        for key, value in extra.items():
            base[key] = (
                merge(base.get(key, {}), value)
                if isinstance(value, dict) and isinstance(base.get(key), dict)
                else value
            )
        return base

    cfg = merge(cfg, overlay)
    cfg["device"] = "cpu"
    status, metrics, records = _run(cfg, tmp_path)
    assert status["status"] == "COMPLETED"
    assert all(np.isfinite(r["mae"]) for r in records if "mae" in r)


def test_shared_runtime_run_resolves_repository_data_root(tmp_path):
    """Through ``run_from_project`` (which changes into the paper folder) the data must still load."""
    import os

    from runtime_lib import run_from_project

    cwd = os.getcwd()
    try:
        run_dir = run_from_project(PROJECT_DIR, ["--outdir", str(tmp_path)])
    finally:
        os.chdir(cwd)
    status = json.loads((run_dir / "run_status.json").read_text())
    assert status["status"] == "COMPLETED"
    assert (
        status["dataset"]["data_root"]
        .replace("\\", "/")
        .endswith("data/kqrc_qgp_energy_forecasting/goiener_smart_meters")
    )
