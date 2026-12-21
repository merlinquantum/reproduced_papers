from __future__ import annotations

import json
import os
from pathlib import Path

from common import PROJECT_DIR, REPO_ROOT, load_runtime_ready_config

import runtime_lib.runtime as runtime_module
from runtime_lib import run_from_project


def test_shared_runtime_dispatches_to_runner(monkeypatch, tmp_path):
    recorded: dict[str, Path] = {}

    def fake_import_callable(name: str):
        assert name == "lib.runner.train_and_evaluate"

        def _runner(cfg, run_dir: Path):
            recorded["cfg"] = cfg
            recorded["run_dir"] = run_dir

        return _runner

    monkeypatch.setattr(runtime_module, "import_callable", fake_import_callable)
    original_cwd = Path.cwd()
    try:
        run_dir = run_from_project(
            PROJECT_DIR,
            ["--n-trials", "3", "--shard-count", "4", "--outdir", str(tmp_path)],
        )
    finally:
        os.chdir(original_cwd)

    assert recorded.get("run_dir") == run_dir
    assert recorded["cfg"]["hpo"]["n_trials"] == 3
    assert recorded["cfg"]["shard"]["count"] == 4


def test_tiny_run_writes_the_contract_artifacts(tmp_path):
    """Two trials on Friedman d=5: every artifact exists and is consistent."""
    from lib import runner

    cfg = load_runtime_ready_config()
    cfg["data_root"] = str(REPO_ROOT / "data")
    cfg["hpo"]["n_trials"] = 2
    cfg["artifacts"]["save_gram_matrices"] = True
    cfg["artifacts"]["save_trials"] = True
    run_dir = tmp_path / "run"
    run_dir.mkdir()

    runner.train_and_evaluate(cfg, run_dir)

    for name in (
        "run.log",
        "run_status.json",
        "config_snapshot.json",
        "metrics.json",
        "results.jsonl",
        "results.csv",
    ):
        assert (run_dir / name).exists(), name
    status = json.loads((run_dir / "run_status.json").read_text(encoding="utf-8"))
    assert status["status"] == "COMPLETED"
    assert status["metrics_path"] == "metrics.json"
    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    # Defaults: 1 dataset x 1 circuit x 1 layer x 2 kernels x 2 regression
    # methods, plus 2 classical baselines.
    assert metrics["summary"]["n_studies"] == 6
    assert len(list((run_dir / "gram").glob("*.npz"))) == 6
    trial_files = sorted((run_dir / "trials").glob("*.json"))
    assert len(trial_files) == 6
    trial_record = json.loads(trial_files[0].read_text(encoding="utf-8"))
    assert len(trial_record["trials"]) == 2
    assert {"min_range", "max_range"} <= set(trial_record["trials"][0]["params"])
    for row in metrics["studies"]:
        assert row["mse_test"] >= 0.0
        assert row["n_trials"] == 2
        assert "trial_history" not in row
    log = (run_dir / "run.log").read_text(encoding="utf-8")
    assert log.count("RUN_COMPLETED") == 1
    assert "TRAIN_TRIAL_COMPLETED" in log


def test_sharding_partitions_the_study_list():
    from lib.runner import select_shard

    studies = list(range(10))
    shards = [select_shard(studies, {"index": i, "count": 3}) for i in range(3)]
    indices = sorted(index for shard in shards for index, _ in shard)
    assert indices == list(range(10))
