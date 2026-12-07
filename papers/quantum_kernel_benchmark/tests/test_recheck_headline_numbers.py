"""Independent recalculation (utils/recheck_headline_numbers.py) on synthetic rows."""

import sys

import numpy as np
import pandas as pd
import pingouin
from common import PROJECT_DIR

sys.path.insert(0, str(PROJECT_DIR / "utils"))
from recheck_headline_numbers import best_layer_per_circuit, semi_partial_spearman  # noqa: E402


def test_semi_partial_spearman_matches_pingouin():
    rng = np.random.default_rng(0)
    covariates = [rng.normal(size=200), rng.uniform(size=200)]
    indicator = (rng.uniform(size=200) < 0.3).astype(float)
    score = 0.5 * indicator + covariates[0] + 0.2 * rng.normal(size=200)
    data = pd.DataFrame(
        {"indicator": indicator, "score": score, "a": covariates[0], "b": covariates[1]}
    )
    expected = pingouin.partial_corr(
        data=data, x="indicator", y="score", y_covar=["a", "b"], method="spearman"
    )["r"].iloc[0]
    assert abs(semi_partial_spearman(indicator, score, covariates) - expected) < 1e-12


def test_tied_cv_objective_goes_to_the_fewest_layers():
    rows = pd.DataFrame(
        {
            "dataset": "two_curves_diff_D2",
            "kernel": "FQK",
            "method": "SVC",
            "circuit": "YZ_CX",
            "num_layers": [3, 1, 2],
            "cv_objective": [1.0, 1.0, 0.9],
            "score": [0.97, 0.99, 0.95],
            "higher_is_better": True,
        }
    )
    fewest = best_layer_per_circuit(rows).set_index("rule")["score"]
    most = best_layer_per_circuit(rows, fewest_layers_on_tie=False).set_index("rule")
    assert fewest["fair_best_cv"] == 0.99
    assert most["score"]["fair_best_cv"] == 0.97
    assert fewest["paper_best_test"] == 0.99
