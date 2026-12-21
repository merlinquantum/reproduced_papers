"""Phase 5 learning-rate tuning plans: coverage and the predeclared selection rule."""

from __future__ import annotations

import common
import pytest
from lib.analysis import expand_plan, load_plan, select_candidate

TUNING_SWEEPS = (
    "tune_slimqfl",
    "tune_vanilla_qfl",
    "tune_classical_fl",
    "tune_logistic_fl",
)
LEARNING_RATES = [0.003, 0.01, 0.03, 0.1]


@pytest.mark.parametrize("sweep_id", TUNING_SWEEPS)
def test_tuning_plan_covers_grid_on_validation(sweep_id):
    plan = load_plan(common.PROJECT_DIR / "utils" / "sweep_plans" / f"{sweep_id}.json")
    assert plan["metric"] == "last10_mean_validation_accuracy"
    assert plan["direction"] == "maximize"
    runs = expand_plan(plan)
    assert len(runs) == len(LEARNING_RATES) * 3
    assert sorted({run["candidate"]["training.lr"] for run in runs}) == LEARNING_RATES
    assert {run["seed"] for run in runs} == {0, 1, 2}
    config = runs[0]["candidate"]["config"]
    assert config.startswith("configs/a1_"), "tuning must use the ideal-channel configs"


def _rows(means):
    return [
        {
            "label": f"lr={lr}",
            "candidate": {"training.lr": lr},
            "status": "COMPLETE",
            "metric_mean": mean,
        }
        for lr, mean in means.items()
    ]


def test_selection_prefers_paper_lr_within_tolerance_then_smaller_lr():
    plan = load_plan(common.PROJECT_DIR / "utils" / "sweep_plans" / "tune_slimqfl.json")
    tied_with_paper = _rows({0.003: 0.50, 0.01: 0.601, 0.03: 0.604, 0.1: 0.55})
    assert (
        select_candidate(plan, tied_with_paper, "COMPLETE SWEEP")["selected_candidate"][
            "training.lr"
        ]
        == 0.01
    )
    tied_without_paper = _rows({0.003: 0.50, 0.01: 0.55, 0.03: 0.604, 0.1: 0.601})
    assert (
        select_candidate(plan, tied_without_paper, "COMPLETE SWEEP")[
            "selected_candidate"
        ]["training.lr"]
        == 0.03
    )
    clear_winner = _rows({0.003: 0.50, 0.01: 0.55, 0.03: 0.58, 0.1: 0.65})
    assert (
        select_candidate(plan, clear_winner, "COMPLETE SWEEP")["selected_candidate"][
            "training.lr"
        ]
        == 0.1
    )
