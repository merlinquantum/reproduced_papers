"""Paired decision rules of lib/analysis.py (Fair Baseline Plan)."""

from __future__ import annotations

import common  # noqa: F401  (puts the repository on sys.path)
import numpy as np
import pytest
from kqrc_qgp_energy_forecasting.lib import analysis


def _rows(model, values, seeds=(None,)):
    return [
        {
            "model": model,
            "triplet": "B",
            "window": w,
            "customer_index": c,
            "mae": v + 0.01 * (s or 0),
            "abs_error_per_horizon": [v] * 5,
        }
        for (w, c), v in values.items()
        for s in seeds
    ]


def test_unit_errors_average_seeds_within_unit():
    rows = _rows("kqrc_rm", {(0, 1): 0.2, (1, 1): 0.4}, seeds=(0, 1, 2))
    errors = analysis.unit_errors(rows, "kqrc_rm", analysis.UNIT_KEYS["kqrc_benchmark"])
    assert errors[("B", 0, 1)] == pytest.approx(0.21)
    assert len(errors) == 2


def test_paired_comparison_two_se_rule_and_improvement():
    rng = np.random.default_rng(0)
    base = {(w, c): float(rng.uniform(0.2, 0.4)) for w in range(5) for c in range(3)}
    better = {k: v * 0.5 for k, v in base.items()}
    keys = analysis.UNIT_KEYS["kqrc_benchmark"]
    a = analysis.unit_errors(_rows("a", better), "a", keys)
    b = analysis.unit_errors(_rows("b", base), "b", keys)
    result = analysis.paired_comparison(a, b)
    assert result["verdict_2se"] == "a better"
    assert result["improvement"] == pytest.approx(0.5)
    lo, hi = result["improvement_ci95"]
    assert lo <= 0.5 <= hi
    tie = analysis.paired_comparison(b, b)
    assert tie["verdict_2se"] == "tie"


def test_paired_comparison_rejects_unmatched_units():
    with pytest.raises(ValueError):
        analysis.paired_comparison(
            {("x",): 1.0, ("y",): 2.0}, {("x",): 1.0, ("z",): 1.0}
        )
