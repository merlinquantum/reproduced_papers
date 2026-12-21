"""Checks of the Phase 5 Bayes-optimal count read-out (``lib/count_bayes.py``)."""

from __future__ import annotations

import json
from math import comb

import numpy as np
import pytest
from common import load_runtime_ready_config
from lib.count_bayes import (
    bayes_decisions,
    count_patterns,
    expected_error,
    log_multinomial_pmf,
)
from lib.runner import train_and_evaluate
from scipy.stats import binom, multinomial


@pytest.mark.parametrize("outcomes,shots", [(2, 5), (4, 1), (4, 6), (10, 2)])
def test_count_patterns_enumerate_every_composition_once(outcomes, shots):
    patterns = count_patterns(outcomes, shots)
    assert patterns.shape == (comb(shots + outcomes - 1, outcomes - 1), outcomes)
    assert np.all(patterns.sum(axis=1) == shots) and np.all(patterns >= 0)
    assert len({tuple(row) for row in patterns}) == patterns.shape[0]


def test_log_pmf_matches_scipy_and_is_normalized():
    rng = np.random.default_rng(0)
    probs = rng.dirichlet(np.ones(4), size=3)
    patterns = count_patterns(4, 7)
    pmf = np.exp(log_multinomial_pmf(patterns, probs))
    np.testing.assert_allclose(pmf.sum(axis=0), 1.0, rtol=1e-12)
    expected = np.array([[multinomial.pmf(n, 7, p) for p in probs] for n in patterns])
    np.testing.assert_allclose(pmf, expected, rtol=1e-10)


def test_zero_probability_outcomes_are_handled():
    probs = np.array([[1.0, 0.0], [0.5, 0.5]])
    pmf = np.exp(log_multinomial_pmf(count_patterns(2, 3), probs))
    # the 1e-300 probability floor leaves ~1e-300 mass on impossible patterns
    np.testing.assert_allclose(pmf[:, 0], [1.0, 0.0, 0.0, 0.0], atol=1e-250)
    assert np.all(np.isfinite(pmf))


def test_binomial_known_answer():
    """Two classes, one input each: the Bayes rule thresholds the binomial count."""
    shots, p0, p1 = 9, 0.3, 0.6
    probs = np.array([[1 - p0, p0], [1 - p1, p1]])  # outcome 1 = "click"
    labels = np.array([0, 1])
    patterns = count_patterns(2, shots)
    decisions = bayes_decisions(patterns, probs, labels, 2)
    clicks = patterns[:, 1]
    np.testing.assert_array_equal(
        decisions, (binom.pmf(clicks, shots, p1) > binom.pmf(clicks, shots, p0))
    )
    error = expected_error(patterns, decisions, probs, labels)
    by_hand = 0.5 * (
        binom.pmf(clicks[decisions == 1], shots, p0).sum()
        + binom.pmf(clicks[decisions == 0], shots, p1).sum()
    )
    assert error == pytest.approx(by_hand, rel=1e-12)


def test_single_shot_is_majority_of_class_mean_probabilities():
    rng = np.random.default_rng(1)
    probs = rng.dirichlet(np.ones(4), size=40)
    labels = rng.integers(0, 3, size=40)
    patterns = count_patterns(4, 1)
    decisions = bayes_decisions(patterns, probs, labels, 3)
    weighted = np.stack([probs[labels == c].sum(axis=0) for c in range(3)])
    np.testing.assert_array_equal(
        decisions, weighted.argmax(axis=0)[patterns.argmax(axis=1)]
    )


def test_bayes_rule_is_optimal_on_its_own_inputs():
    """On the inputs that define it, no other decision rule has lower expected error."""
    rng = np.random.default_rng(2)
    probs = rng.dirichlet(np.ones(4), size=60)
    labels = rng.integers(0, 2, size=60)
    patterns = count_patterns(4, 3)
    bayes = expected_error(
        patterns, bayes_decisions(patterns, probs, labels, 2), probs, labels
    )
    for _ in range(50):
        other = rng.integers(0, 2, size=patterns.shape[0])
        assert bayes <= expected_error(patterns, other, probs, labels) + 1e-12


def test_missing_class_is_rejected():
    with pytest.raises(ValueError, match="at least one training input"):
        bayes_decisions(
            count_patterns(2, 2), np.full((3, 2), 0.5), np.array([0, 0, 0]), 2
        )


def _tiny_qs_config(tmp_path):
    cfg = load_runtime_ready_config()
    cfg["data_root"] = str(tmp_path / "data")
    cfg["seed"] = 0
    cfg["task"] = {"name": "logspirals", "num_samples_per_class": 30}
    cfg["model"] = {
        "sensor": "qs_general",
        "num_qubits": 2,
        "num_layers": 1,
        "num_shots": 4,
        "angle_factor": 2.0,
    }
    cfg["training"].update(num_models=2, num_rounds=1, epochs_per_round=1)
    cfg["selection"] = {"top_k": 2}
    return cfg


def test_runner_reevaluates_saved_models_of_a_source_run(tmp_path):
    source_cfg = _tiny_qs_config(tmp_path)
    source_run = tmp_path / "sweep" / "runs" / "tiny_qs_s0" / "run_a"
    source_run.mkdir(parents=True)
    source_cfg["run"] = {"candidate": "tiny_qs"}
    train_and_evaluate(source_cfg, source_run)

    cfg = _tiny_qs_config(tmp_path)
    cfg["experiment"] = {"type": "count_bayes_postprocessing"}
    cfg["source"] = {"sweep_dir": str(tmp_path / "sweep"), "candidate": "tiny_qs"}
    run_dir = tmp_path / "out" / "run_b"
    metrics = train_and_evaluate(cfg, run_dir)

    assert (
        json.loads((run_dir / "run_status.json").read_text())["status"] == "COMPLETED"
    )
    assert metrics["num_count_patterns"] == comb(4 + 3, 3)
    assert len(metrics["models"]) == 2
    for record in metrics["models"]:
        assert 0.0 <= record["count_bayes_test_error"] <= 100.0
        assert 0.0 <= record["mlp_test_error"] <= 100.0
    assert metrics["source_run"].endswith("run_a")


def test_runner_rejects_a_source_with_a_different_task(tmp_path):
    source_cfg = _tiny_qs_config(tmp_path)
    source_run = tmp_path / "sweep" / "runs" / "tiny_qs_s0" / "run_a"
    source_run.mkdir(parents=True)
    train_and_evaluate(source_cfg, source_run)

    cfg = _tiny_qs_config(tmp_path)
    cfg["task"]["num_samples_per_class"] = 31
    cfg["experiment"] = {"type": "count_bayes_postprocessing"}
    cfg["source"] = {"sweep_dir": str(tmp_path / "sweep"), "candidate": "tiny_qs"}
    with pytest.raises(ValueError, match="'task' section differs"):
        train_and_evaluate(cfg, tmp_path / "out" / "run_c")
