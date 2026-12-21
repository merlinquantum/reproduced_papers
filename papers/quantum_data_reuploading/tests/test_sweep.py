"""Checks of the sweep coordinator on a tiny plan."""

from __future__ import annotations

import json

import pytest
from common import PROJECT_DIR  # noqa: F401  (puts the project on sys.path)
from utils.run_sweep import SweepCoordinator, load_plan, summarize


def _tiny_plan(seeds=(0, 1)) -> dict:
    return {
        "name": "tiny",
        "description": "two depths, tiny epochs",
        "selection": "none",
        "candidates": [
            {
                "label": f"L{depth}",
                "config": "configs/purity_original.json",
                "args": ["--layers", str(depth), "--epochs", "3"],
            }
            for depth in (1, 2)
        ],
        "seeds": list(seeds),
        "paper_test_accuracy": {"L1": 0.51},
    }


def test_every_shipped_plan_loads():
    for path in sorted((PROJECT_DIR / "configs" / "sweeps").glob("*.json")):
        plan = load_plan(path)
        assert plan["candidates"] and plan["seeds"]


def test_load_plan_rejects_duplicate_labels(tmp_path):
    plan = _tiny_plan()
    plan["candidates"][1]["label"] = "L1"
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(plan))
    with pytest.raises(ValueError, match="unique"):
        load_plan(path)


def test_tiny_sweep_completes_and_summarizes(tmp_path):
    sweep_dir = tmp_path / "sweep_tiny"
    terminal = SweepCoordinator(_tiny_plan(), sweep_dir, workers=2).run()
    assert terminal == "COMPLETED"
    status = json.loads((sweep_dir / "sweep_status.json").read_text())
    assert status["status"] == "COMPLETED" and status["expected_runs"] == 4
    assert all(run["status"] == "COMPLETED" for run in status["runs"])
    log = (sweep_dir / "sweep.log").read_text()
    assert log.count("SWEEP_STARTED") == 1 and log.count("SWEEP_COMPLETED") == 1
    assert log.count("CANDIDATE_STARTED") == 4 and log.count("CANDIDATE_COMPLETED") == 4
    summary = json.loads((sweep_dir / "summary.json").read_text())
    assert summary["coverage"] == "COMPLETE SWEEP" and summary["successful_runs"] == 4
    one = summary["candidates"]["L1"]
    assert one["best_validation"]["test_accuracy"]["n"] == 2
    assert one["paper_test_accuracy"] == 0.51


def test_missing_run_makes_the_summary_partial(tmp_path):
    sweep_dir = tmp_path / "sweep_tiny"
    coordinator = SweepCoordinator(_tiny_plan(seeds=(0,)), sweep_dir, workers=2)
    coordinator.run()
    status = json.loads((sweep_dir / "sweep_status.json").read_text())
    status["runs"][0]["status"] = "FAILED"
    status["runs"][0]["error"] = "forced for the test"
    summary = summarize(sweep_dir, status, coordinator.plan)
    assert summary["coverage"] == "PARTIAL SWEEP"
    assert any("forced for the test" in problem for problem in summary["problems"])
    assert summary["candidates"]["L1"]["successful_runs"] == 0
