"""Sweep planning and summary helpers in ``utils/``."""

from __future__ import annotations

import sys

import numpy as np
import pytest
from common import PROJECT_DIR

sys.path.insert(0, str(PROJECT_DIR / "utils"))

import run_sweep  # noqa: E402
import summarize_sweep  # noqa: E402

SPEC = {
    "sweep_id": "test",
    "base_config": "configs/metric_learning_original.json",
    "candidates": {"grid": {"model.n_photons": [1, 2]}},
    "repetitions": {"seed": [0, 1, 2]},
    "linked": {"training.spsa_seed": "seed"},
    "constant": {"training.epochs": 7},
}


def test_plan_is_full_candidate_by_repetition_product():
    runs = run_sweep.plan_runs(SPEC)
    assert len(runs) == 6
    assert {(r["candidate"]["model.n_photons"], r["seed"]) for r in runs} == {
        (n, s) for n in (1, 2) for s in (0, 1, 2)
    }
    assert len({r["run_key"] for r in runs}) == 6


def test_plan_requires_a_seed_source():
    spec = {**SPEC, "repetitions": {"task.init_seed": [0, 1]}}
    with pytest.raises(ValueError, match="seed"):
        run_sweep.plan_runs(spec)


def test_overlay_applies_candidate_constant_link_and_identity(tmp_path):
    run = run_sweep.plan_runs(SPEC)[4]
    config = run_sweep.overlay_config(SPEC, run, "test", tmp_path)
    assert config["model"]["n_photons"] == run["candidate"]["model.n_photons"]
    assert config["training"]["epochs"] == 7
    assert config["training"]["spsa_seed"] == run["seed"] == config["seed"]
    assert config["outdir"] == str(tmp_path)
    assert config["sweep"] == {
        "sweep_id": "test",
        "candidate": run["candidate"],
        "repetition": run["repetition"],
    }


def test_wilson_interval_bounds():
    low, high = summarize_sweep.wilson_interval(57, 100)
    assert low < 0.57 < high
    assert low == pytest.approx(0.4721, abs=1e-3)
    assert high == pytest.approx(0.6624, abs=1e-3)
    low0, high0 = summarize_sweep.wilson_interval(0, 100)
    assert low0 == pytest.approx(0.0, abs=1e-12) and 0.03 < high0 < 0.04


def test_padding_follows_authors_tolerant_mean():
    curve = np.array([3.0, 2.0, 1.0])
    assert summarize_sweep.padded(curve, 5).tolist() == [3.0, 2.0, 1.0, 1.0, 1.0]
    assert summarize_sweep.padded(np.arange(10.0), 4).tolist() == [0.0, 1.0, 2.0, 3.0]


def test_learning_rate_selection_tie_rule():
    import select_learning_rates

    def table(means):
        return {lr: dict.fromkeys(range(3), mean) for lr, mean in means.items()}

    clear = select_learning_rates.select(
        table({0.3: 1.0, 0.1: 2.0, 0.03: 3.0, 0.01: 4.0})
    )
    assert clear["selected_lr"] == 0.3 and clear["tied"] == [0.3]
    # 0.3 and 0.1 within 5 %: the one closest to the paper's 0.1 wins.
    tied = select_learning_rates.select(
        table({0.3: 1.0, 0.1: 1.04, 0.03: 3.0, 0.01: 4.0})
    )
    assert tied["tied"] == [0.1, 0.3] and tied["selected_lr"] == 0.1
    # 0.3 and 0.03 tied and equidistant from 0.1: the larger lr wins.
    equidistant = select_learning_rates.select(
        table({0.3: 1.0, 0.1: 2.0, 0.03: 1.01, 0.01: 4.0})
    )
    assert equidistant["selected_lr"] == 0.3


def test_holm_correction():
    import report_comparison

    adjusted = report_comparison.holm([0.01, 0.04, 0.03, 0.002])
    assert adjusted == pytest.approx([0.03, 0.06, 0.06, 0.008])
