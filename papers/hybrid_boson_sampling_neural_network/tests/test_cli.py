from __future__ import annotations

import json
from copy import deepcopy

import pytest
from common import PROJECT_DIR, build_project_cli_parser, load_runtime_ready_config

from runtime_lib.config import deep_update, load_config
from runtime_lib.dtypes import resolve_config_dtypes


def test_cli_help_exits_cleanly():
    parser, _ = build_project_cli_parser()
    with pytest.raises(SystemExit) as exc:
        parser.parse_args(["--help"])
    assert exc.value.code == 0


def overlay(name: str) -> dict:
    cfg = deep_update(
        deepcopy(load_runtime_ready_config()),
        load_config(PROJECT_DIR / "configs" / name),
    )
    return resolve_config_dtypes(cfg)


@pytest.mark.parametrize(
    "name", sorted(path.name for path in (PROJECT_DIR / "configs").glob("*.json"))
)
def test_every_config_expands(name):
    from lib.runner import grid_points

    cfg = overlay(name)
    assert cfg["experiment"]["kind"] in (
        "kernel_model",
        "classical_baselines",
        "nystrom",
    )
    if cfg["experiment"]["kind"] != "classical_baselines":
        assert grid_points(cfg)
    assert "<<" not in json.dumps(cfg, default=str)


@pytest.mark.parametrize(
    "name", sorted(path.name for path in (PROJECT_DIR / "configs").glob("*.json"))
)
def test_every_candidate_gets_a_unique_run_slug(name):
    from lib.runner import _candidate_slug, candidates

    units = candidates(overlay(name))
    slugs = [_candidate_slug(index, unit) for index, unit in enumerate(units)]
    assert len(set(slugs)) == len(slugs)


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _check_run_dir(run_dir, require_training=True):
    status = _read(run_dir / "run_status.json")
    log = (run_dir / "run.log").read_text(encoding="utf-8")
    assert status["status"] == "COMPLETED"
    assert status["log_path"] == "run.log"
    for event in ("RUN_STARTED", "DATASET_READY", "METRICS_WRITTEN", "RUN_COMPLETED"):
        assert log.count(f"] {event} |") == 1, event
    if require_training:
        assert log.count("] TRAINING_STARTED |") == 1
    return status


def _run(name: str, tmp_path, **changes):
    from lib import runner

    cfg = overlay(name)
    for dotted, value in changes.items():
        section, key = dotted.split("__")
        cfg[section][key] = value
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    runner.train_and_evaluate(cfg, run_dir)
    training = cfg["experiment"]["kind"] != "classical_baselines"
    if (run_dir / "sweep_status.json").exists():
        sweep = _read(run_dir / "sweep_status.json")
        assert sweep["status"] == "COMPLETED"
        assert (
            len(sweep["runs"]) == sweep["expected_runs"] == len(runner.candidates(cfg))
        )
        for entry in sweep["runs"]:
            status = _check_run_dir(run_dir / entry["run_dir"], training)
            assert status["sweep_id"] == sweep["sweep_id"]
            assert status["candidate"] == entry["candidate"]
        sweep_log = (run_dir / "sweep.log").read_text(encoding="utf-8")
        assert sweep_log.count("] CANDIDATE_COMPLETED |") == len(sweep["runs"])
        assert sweep_log.count("] SWEEP_COMPLETED |") == 1
    else:
        _check_run_dir(run_dir, training)
    return _read(run_dir / "metrics.json")


def test_candidate_config_runs_one_candidate():
    from lib.runner import candidate_config, candidates

    cfg = overlay("table1_mnist_original.json")
    units = candidates(cfg)
    assert len(units) == 5 * 5
    single = candidate_config(cfg, units[7])
    assert candidates(single) == [units[7]]


def test_kernel_model_smoke(tmp_path):
    metrics = _run("smoke.json", tmp_path)
    record = metrics["records"][0]
    assert 0.0 <= record["test_accuracy"] <= 1.0
    assert len(record["history"]) == 2
    assert "readout" in record and "diagnostics" in record and "tuned_c" in record
    assert record["d_circuit"] == 30


def test_classical_baselines_smoke(tmp_path):
    metrics = _run("smoke_baselines.json", tmp_path)
    record = metrics["records"][0]
    for name in ("paper_linear", "paper_sigmoid", "paper_nn", "tuned_rbf", "tuned_nn"):
        assert 0.0 <= record[name]["test_accuracy"] <= 1.0


def test_nystrom_smoke(tmp_path):
    metrics = _run("smoke_nystrom.json", tmp_path)
    assert [record["n_landmarks"] for record in metrics["records"]] == [5, 20]


def test_controls_smoke(tmp_path):
    metrics = _run("smoke_controls.json", tmp_path, training__epochs=1)
    kinds = {record["kernel"] for record in metrics["records"]}
    assert kinds == {"gaussian_embedding", "boson_distinguishable", "boson_partial"}


def test_merlin_smoke(tmp_path):
    pytest.importorskip("merlin")
    metrics = _run("smoke_merlin.json", tmp_path)
    record = metrics["records"][0]
    assert record["kernel"] == "merlin_fidelity"
    assert 0.0 <= record["test_accuracy"] <= 1.0
    assert len(record["history"]) == 2
    noise = record["merlin_noise_eval"]
    assert set(noise) == {"transmittance_0p7", "indistinguishability_0p9"}
    # MerLin's lossy-kernel definition at x1 = x2 for n = 2 (LOG.md Phase 4 amendment).
    eta = 0.7
    self_overlap = eta**4 + 2 * eta**2 * (1 - eta) ** 2 + (1 - eta) ** 4
    assert noise["transmittance_0p7"]["diagonal_mean"] == pytest.approx(
        self_overlap, abs=1e-5
    )
    assert noise["indistinguishability_0p9"]["diagonal_mean"] == pytest.approx(
        1.0, abs=1e-5
    )
    summary = metrics["summary"][0]
    assert "merlin_noise_eval.transmittance_0p7.test_accuracy_mean" in summary
