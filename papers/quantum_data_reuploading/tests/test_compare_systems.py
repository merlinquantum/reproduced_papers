"""Checks of the Phase 5 comparison logic on synthetic records."""

from __future__ import annotations

import json

import pytest
from common import PROJECT_DIR  # noqa: F401  (puts the project on sys.path)
from utils.compare_systems import _load_sweep, build_records, separation


def _sweep(label_to_stats: dict[str, tuple[float, float, int]]) -> dict:
    candidates = {}
    for label, (mean, std, parameters) in label_to_stats.items():
        aggregate = {"test_accuracy": {"mean": mean, "std": std}}
        candidates[label] = {
            "best_validation": aggregate,
            "final_epoch": aggregate,
            "parameter_count": parameters,
            "successful_runs": 5,
            "expected_runs": 5,
            "paper_test_accuracy": None,
        }
    return {
        "summary": {"candidates": candidates},
        "wall": {label: [1.0, 3.0] for label in label_to_stats},
        "directory": "sweep_x",
    }


def test_records_pair_systems_by_depth_and_compute_mean_wall_clock():
    sweeps = {
        "gate": _sweep({"L1": (0.5, 0.02, 20), "L2": (0.7, 0.02, 36)}),
        "classical": _sweep({"L1": (0.6, 0.02, 21), "L2": (0.9, 0.02, 36)}),
    }
    records = build_records("Task", sweeps)
    assert [(r["layers"], r["system"]) for r in records] == [
        (1, "gate"),
        (1, "classical"),
        (2, "gate"),
        (2, "classical"),
    ]
    assert records[0]["wall_seconds_mean"] == pytest.approx(2.0)
    assert records[1]["parameters"] == 21


def test_separation_uses_the_larger_standard_deviation_as_the_tie_rule():
    sweeps = {
        "gate": _sweep({"L1": (0.80, 0.10, 20), "L2": (0.70, 0.02, 36)}),
        "classical": _sweep({"L1": (0.86, 0.03, 21), "L2": (0.80, 0.02, 36)}),
    }
    sentences = separation(build_records("Task", sweeps), "classical")
    assert "tied" in sentences[0]  # +0.06 < larger std 0.10
    assert "separated" in sentences[1]  # +0.10 > larger std 0.02


def test_an_incomplete_sweep_is_rejected(tmp_path):
    (tmp_path / "summary.json").write_text(
        json.dumps(
            {"complete_sweep": False, "problems": ["missing runs"], "candidates": {}}
        )
    )
    with pytest.raises(ValueError, match="not a complete sweep"):
        _load_sweep(tmp_path)
