"""Decision rule and aggregation of ``utils/compare_methods.py``."""

from __future__ import annotations

import math
import sys

from common import PROJECT_DIR

sys.path.insert(0, str(PROJECT_DIR / "utils"))

import compare_methods  # noqa: E402

SIZES = [25, 100]


def _cell(accuracy, accuracy_std, cost, cost_std, reached):
    return {
        "accuracy": (accuracy, accuracy_std),
        "cost": (cost, cost_std),
        "reached": reached,
    }


def _dual(costs):
    return {rows: _cell(1.0, 0.0, cost, 0.0, 10) for rows, cost in zip(SIZES, costs)}


def test_supported_needs_cost_reliability_and_accuracy():
    pegasos = {25: _cell(0.97, 0.05, 1000, 500, 9), 100: _cell(1.0, 0.0, 1000, 500, 10)}
    assert compare_methods.decide(pegasos, _dual([4000, 30000]), SIZES).startswith(
        "SUPPORTED"
    )


def test_unreliable_or_less_accurate_pegasos_is_partial():
    dual = _dual([4000, 30000])
    few_seeds = {
        25: _cell(0.97, 0.05, 1000, 500, 7),
        100: _cell(1.0, 0.0, 1000, 500, 10),
    }
    less_accurate = {
        25: _cell(0.90, 0.05, 1000, 500, 9),
        100: _cell(1.0, 0.0, 1000, 500, 10),
    }
    for pegasos in (few_seeds, less_accurate):
        assert compare_methods.decide(pegasos, dual, SIZES).startswith(
            "PARTIALLY_SUPPORTED"
        )


def test_cheaper_dual_at_large_size_is_unsupported():
    pegasos = {25: _cell(1.0, 0.0, 1000, 100, 10), 100: _cell(1.0, 0.0, 5000, 100, 10)}
    assert compare_methods.decide(pegasos, _dual([4000, 3000]), SIZES).startswith(
        "UNSUPPORTED"
    )


def test_summarize_cell_ignores_seeds_that_miss_the_target():
    per_seed = [
        {
            "final_test_accuracy": 1.0,
            "kernel_evaluations_to_test_accuracy_95": 100,
            "training_kernel_evaluations": 400,
        },
        {
            "final_test_accuracy": 0.8,
            "kernel_evaluations_to_test_accuracy_95": None,
            "training_kernel_evaluations": 600,
        },
    ]
    cell = compare_methods.summarize_cell(per_seed)
    assert cell["reached"] == 1
    assert cell["cost"][0] == 100 and math.isnan(cell["cost"][1])
    assert cell["total_cost"] == 500
    assert math.isclose(cell["accuracy"][0], 0.9)


def test_log_log_slope_recovers_a_power_law():
    assert math.isclose(
        compare_methods.log_log_slope([10, 100, 1000], [3e2, 3e4, 3e6]), 2.0
    )
