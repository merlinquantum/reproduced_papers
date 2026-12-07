"""Hyperparameter-score correlations of paper Figs. 7 and G11."""

import sys

import numpy as np
import pandas as pd
import pytest
from common import PROJECT_DIR

sys.path.insert(0, str(PROJECT_DIR / "utils"))
from plot_correlations import (  # noqa: E402
    G11_ROWS,
    all_correlations,
    correlation_matrices,
    figure_panels,
    model_variables,
)


def test_model_variables_follow_the_paper_matrices():
    assert model_variables("FQK", "KRR") == [
        "score",
        "num_layers",
        "param_alpha",
        "feature_width",
    ]
    assert model_variables("PQK", "SVR") == [
        "score",
        "num_layers",
        "param_C",
        "param_epsilon",
        "param_outer_gamma",
        "feature_width",
    ]
    assert model_variables("PQK", "SVC") == [
        "score",
        "num_layers",
        "param_C",
        "param_outer_gamma",
        "feature_width",
    ]


def test_photonic_matrices_add_the_photon_number_after_the_layers():
    assert model_variables("PQK", "SVR", with_photons=True) == [
        "score",
        "num_layers",
        "num_photons",
        "param_C",
        "param_epsilon",
        "param_outer_gamma",
        "feature_width",
    ]


def test_fig_g11_layout_is_three_rows_of_four_as_in_the_paper():
    models = {
        "friedman": [("FQK", "KRR"), ("FQK", "SVR"), ("PQK", "KRR"), ("PQK", "SVR")],
        "nh3_pes": [("FQK", "KRR"), ("FQK", "SVR"), ("PQK", "KRR"), ("PQK", "SVR")],
        "two_curves_diff": [("FQK", "SVC"), ("PQK", "SVC")],
        "hidden_manifold_diff": [("FQK", "SVC"), ("PQK", "SVC")],
    }
    correlations = pd.DataFrame(
        [
            {"family": family, "kernel": kernel, "method": method}
            for family, pairs in models.items()
            for kernel, method in pairs
        ]
    )
    layout = figure_panels(correlations, G11_ROWS)
    assert [len(row_panels) for row_panels in layout] == [4, 4, 4]
    assert layout[2] == [
        ("two_curves_diff", "FQK", "SVC"),
        ("two_curves_diff", "PQK", "SVC"),
        ("hidden_manifold_diff", "FQK", "SVC"),
        ("hidden_manifold_diff", "PQK", "SVC"),
    ]


def test_spearman_matrix_matches_known_ranks():
    rows = pd.DataFrame(
        {
            "a": [1.0, 2.0, 3.0, 4.0],
            "b": [10.0, 20.0, 30.0, 40.0],
            "c": [4.0, 3.0, 2.0, 1.0],
        }
    )
    coefficients, p_values = correlation_matrices(rows, ["a", "b", "c"])
    assert coefficients.loc["a", "b"] == pytest.approx(1.0)
    assert coefficients.loc["a", "c"] == pytest.approx(-1.0)
    assert p_values.loc["a", "b"] == pytest.approx(0.0, abs=1e-12)


def test_non_finite_hyperparameter_is_rejected():
    rows = pd.DataFrame({"a": [1.0, np.nan, 3.0], "b": [1.0, 2.0, 3.0]})
    with pytest.raises(ValueError, match="Non-finite"):
        correlation_matrices(rows, ["a", "b"])


def test_all_correlations_uses_every_study_of_a_family():
    rng = np.random.default_rng(0)
    count = 30
    table = pd.DataFrame(
        {
            "family": "friedman",
            "kernel": "FQK",
            "method": "KRR",
            "task": "regression",
            "circuit": "YZ_CX",
            "num_layers": rng.integers(1, 9, count),
            "param_alpha": rng.uniform(1e-6, 1.0, count),
            "feature_width": rng.uniform(0.1, 3.0, count),
        }
    )
    # The test score rises with the regularization: rho = 1 in the table.
    table["primary"] = table["param_alpha"] * 2.0
    correlations = all_correlations(table)
    score_vs_alpha = correlations[
        (correlations["row"] == "param_alpha") & (correlations["column"] == "score")
    ]
    assert len(correlations) == 6  # 4 variables -> 6 pairs
    assert score_vs_alpha["spearman_rho"].iloc[0] == pytest.approx(1.0)
    assert (correlations["n_studies"] == count).all()
