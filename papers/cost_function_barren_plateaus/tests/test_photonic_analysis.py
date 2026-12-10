"""Predeclared Phase 4 analysis rules in utils/plot_photonic_{variance,training}.py."""

from __future__ import annotations

import math
import sys

import numpy as np
import pytest
from common import PROJECT_DIR

sys.path.insert(0, str(PROJECT_DIR / "utils"))
pytest.importorskip("matplotlib")

import plot_photonic_training  # noqa: E402
import plot_photonic_variance  # noqa: E402


def test_depth_one_closed_form_matches_monte_carlo_of_the_product_ansatz():
    rng = np.random.default_rng(0)
    theta = rng.uniform(0, 2 * math.pi, (400_000, 3))
    stay = np.cos(theta / 2) ** 2
    global_gradient = 0.5 * np.sin(theta[:, 0]) * stay[:, 1:].prod(axis=1)
    local_gradient = 0.5 * np.sin(theta[:, 0]) / 3
    assert global_gradient.var() == pytest.approx(
        plot_photonic_variance.depth_one_closed_form("global", 3), rel=0.02
    )
    assert local_gradient.var() == pytest.approx(
        plot_photonic_variance.depth_one_closed_form("local", 3), rel=0.02
    )


def _fit(depth_rule, cost, parameter, slope, exponential, polynomial):
    return {
        "depth_rule": depth_rule,
        "cost": cost,
        "parameter": parameter,
        "log10_slope_per_photon": slope,
        "exponential_decay_detected": exponential,
        "polynomial": polynomial,
    }


def test_shallow_contrast_rule_requires_every_parameter_and_depth():
    fits = []
    for depth_rule in plot_photonic_variance.SHALLOW_DEPTH_RULES:
        for parameter in plot_photonic_variance.PARAMETERS:
            fits.append(_fit(depth_rule, "global", parameter, -0.9, True, False))
            fits.append(_fit(depth_rule, "local", parameter, -0.2, False, True))
    assert plot_photonic_variance.shallow_contrast_checks(fits)[
        "preserved_for_all_parameters_and_shallow_depths"
    ]
    # Exponential local decay steeper than 1/3 of the global slope breaks the rule.
    fits[-1] = _fit("4", "local", "mean_theta", -0.5, True, False)
    checks = plot_photonic_variance.shallow_contrast_checks(fits)
    assert not checks["preserved_for_all_parameters_and_shallow_depths"]
    assert checks["preserved_count"] == checks["evaluated_count"] - 1


def _row(n_photons, cost, final, shots):
    return {
        "n_photons": n_photons,
        "cost": cost,
        "final_exact_training_cost": final,
        "shots_to_cost_0.1": shots,
    }


def test_training_checks_pool_large_sizes_and_ignore_non_crossing_runs():
    rows, summary = [], []
    for n in range(3, 9):
        for cost, shots in (("global", 10.0**n), ("local", 1e3 * n)):
            trained = cost == "local" or n < 6
            rows.append(
                _row(n, cost, 1e-3 if trained else 1.0, shots if trained else None)
            )
            summary.append(
                {
                    "n_photons": n,
                    "cost": cost,
                    "runs_reaching_cost_0.1": 1 if trained else 0,
                    "median_shots_to_cost_0.1": shots if trained else math.nan,
                }
            )
    checks = plot_photonic_training.predeclared_checks(rows, summary, 6, 1e-2)
    assert checks["pooled_trained"] == {
        "global": {"trained": 0, "runs": 3},
        "local": {"trained": 3, "runs": 3},
    }
    assert checks["global_trained_fraction_lower"]
    assert checks["median_shots_to_cost_0.1_fits"]["global"]["n_photons_used"] == [
        3,
        4,
        5,
    ]
    assert checks["median_shots_to_cost_0.1_fits"]["global"][
        "log10_slope_per_photon"
    ] == pytest.approx(1.0)
    assert checks["contrast_preserved_by_plan_rule"]


import plot_photonic_depth  # noqa: E402


def test_trap_flag_marks_empty_target_modes_only():
    assert plot_photonic_depth.is_trapped(1 / 6, 6)
    assert plot_photonic_depth.is_trapped(2 / 6 + 0.001, 6)
    assert not plot_photonic_depth.is_trapped(0.009, 6)
    assert not plot_photonic_depth.is_trapped(0.25, 6)


def _depth_run(depth, seed, shots):
    return {"depth": depth, "seed": seed, "shots_to_0.05": shots, "shots_to_0.02": None}


def _depth_table(rows):
    table = []
    for depth in sorted({r["depth"] for r in rows}):
        shots = [
            r["shots_to_0.05"]
            for r in rows
            if r["depth"] == depth and r["shots_to_0.05"]
        ]
        table.append(
            {
                "depth": depth,
                "threshold": 0.05,
                "seeds_crossing": len(shots),
                "shots_median": float(np.median(shots)) if shots else math.nan,
            }
        )
    return table


def test_depth_trend_verdicts():
    growing = [
        _depth_run(d, s, 10.0 ** (3 + 0.2 * d + 0.01 * s))
        for d in (2, 4, 6, 8)
        for s in (1, 2, 3)
    ]
    verdict = plot_photonic_depth.depth_trend_verdict(
        growing, _depth_table(growing), 0.05
    )
    assert verdict["verdict"] == "trend reproduced"
    assert verdict["growth_factor_per_column"] == pytest.approx(10**0.2, rel=1e-6)
    flat = [_depth_run(d, s, 1e4 * (1 + 0.1 * s)) for d in (2, 4, 6) for s in (1, 2, 3)]
    assert (
        plot_photonic_depth.depth_trend_verdict(flat, _depth_table(flat), 0.05)[
            "verdict"
        ]
        == "not detected"
    )
    sparse = [_depth_run(d, 1, 1e4) for d in (2, 4, 6)]
    assert (
        plot_photonic_depth.depth_trend_verdict(sparse, _depth_table(sparse), 0.05)[
            "verdict"
        ]
        == "inconclusive"
    )


import build_comparison_table  # noqa: E402


def _variance_fit(r2_exp, r2_pow, slope):
    return {
        "exponential_r_squared": r2_exp,
        "power_law_r_squared": r2_pow,
        "slope": slope,
    }


def test_comparison_classifier_and_claim_wording():
    global_fit = _variance_fit(0.999, 0.90, -0.55)
    assert (
        build_comparison_table._contrast(
            global_fit, _variance_fit(0.90, 0.999, -0.05), "slope"
        )
        == "contrast supported"
    )
    assert (
        build_comparison_table._contrast(
            global_fit, _variance_fit(0.997, 0.99, -0.27), "slope"
        )
        == "both exponential"
    )
    assert build_comparison_table._decision(
        "C3 (deep control)", "both exponential"
    ).startswith("C3 supported")
    assert build_comparison_table._decision("C3", "contrast supported").startswith(
        "C3 not reproduced"
    )
    assert (
        build_comparison_table._decision("C1+C2", "contrast supported")
        == "contrast supported"
    )


def test_comparison_requires_every_planned_run():
    with pytest.raises(ValueError, match="expected 120"):
        build_comparison_table._require_count("E3", 119)
