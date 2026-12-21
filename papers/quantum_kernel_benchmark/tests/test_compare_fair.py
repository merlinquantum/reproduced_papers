"""Fair comparison rules (utils/compare_fair.py) on synthetic rows."""

import itertools
import sys

import numpy as np
import pandas as pd
import pytest
from common import PROJECT_DIR

sys.path.insert(0, str(PROJECT_DIR / "utils"))
from compare_fair import (  # noqa: E402
    GATE_POOL_SIZE,
    c2_verdict,
    cell_table,
    effects_table,
    holm,
    pool_scores,
    score_pools,
    seed_table,
    side,
    subset_pick_weights,
)


def test_subset_weights_match_enumerating_every_subset():
    rng = np.random.default_rng(0)
    pool = pd.DataFrame(
        {
            "cv_objective": rng.normal(size=7),
            "study_index": np.arange(7),
            "primary": rng.uniform(size=7),
        }
    )
    expected = np.mean(
        [
            pool.loc[list(subset)].sort_values("cv_objective").iloc[-1]["primary"]
            for subset in itertools.combinations(range(7), 3)
        ]
    )
    scores = pool_scores(pool)
    assert scores["matched_k3"] == pytest.approx(expected)
    assert scores["full_pool_cv"] == pool.loc[pool["cv_objective"].idxmax(), "primary"]
    assert subset_pick_weights(72).sum() == pytest.approx(1.0)
    # With three candidates the matched rule is plain CV selection.
    assert subset_pick_weights(3) == pytest.approx([1, 0, 0])
    with pytest.raises(ValueError, match="smaller"):
        subset_pick_weights(2)


def test_cv_ties_go_to_the_lower_study_index():
    pool = pd.DataFrame(
        {
            "cv_objective": [0.5, 0.5, 0.1],
            "study_index": [9, 4, 1],
            "primary": [1.0, 2.0, 3.0],
        }
    )
    assert pool_scores(pool)["full_pool_cv"] == 2.0


def test_tie_band_and_effect_direction():
    assert side(np.log10(1 / 1.2), "regression") == "quantum better"
    assert side(np.log10(1.05), "regression") == "tie"
    assert side(np.log10(1.2), "regression") == "classical better"
    assert side(0.03, "classification") == "quantum better"
    assert side(-0.01, "classification") == "tie"


def test_holm_matches_the_step_down_rule():
    assert holm([0.01, 0.04, 0.03, float("nan")])[:3] == pytest.approx(
        [0.03, 0.06, 0.06]
    )
    assert np.isnan(holm([0.01, float("nan")])[1])


def _rows(datasets, offsets, quantum_shift, rng):
    """Study rows: a 3-kernel classical pool and a 72-candidate gate FQK pool."""
    records = []
    index = 0
    for offset in offsets:
        for family, variable, task, method in datasets:
            dataset = f"{family}_{variable}"
            base = (
                rng.uniform(0.01, 0.02)
                if task == "regression"
                else rng.uniform(0.7, 0.8)
            )
            for kernel in ("gaussian", "matern", "rationalquadratic"):
                records.append(
                    {
                        "seed_offset": offset,
                        "family": family,
                        "variable": variable,
                        "dataset": dataset,
                        "task": task,
                        "method": method,
                        "system": "classical",
                        "kernel": "classical",
                        "outer_kernel": kernel,
                        "num_features": 4,
                        "cv_objective": rng.normal(),
                        "study_index": index,
                        "primary": base,
                    }
                )
                index += 1
            shift = quantum_shift.get(family, 0.0)
            for _ in range(GATE_POOL_SIZE):
                score = base * 10**shift if task == "regression" else base + shift
                records.append(
                    {
                        "seed_offset": offset,
                        "family": family,
                        "variable": variable,
                        "dataset": dataset,
                        "task": task,
                        "method": method,
                        "system": "gate FQK",
                        "kernel": "FQK",
                        "outer_kernel": None,
                        "num_features": 4,
                        "cv_objective": rng.normal(),
                        "study_index": index,
                        "primary": score * rng.uniform(0.98, 1.02),
                    }
                )
                index += 1
    return pd.DataFrame(records)


DATASETS = [("friedman", v, "regression", "KRR") for v in range(5, 16)] + [
    ("two_curves_diff", v, "classification", "SVC") for v in range(2, 21)
]


def test_planted_quantum_advantage_is_found_and_decides_c2():
    rng = np.random.default_rng(1)
    rows = _rows(DATASETS, [0], {"friedman": -0.5}, rng)
    seeded = _rows(
        [
            ("friedman", 5, "regression", "KRR"),
            ("two_curves_diff", 13, "classification", "SVC"),
        ],
        [1, 2],
        {"friedman": -0.5},
        rng,
    )
    effects = effects_table(score_pools(pd.concat([rows, seeded], ignore_index=True)))
    cells = cell_table(effects)
    primary = cells[cells["rule"] == "matched_k3"].set_index("family")
    assert primary.loc["friedman", "decision"] == "quantum advantage"
    assert primary.loc["friedman", "quantum_better"] == 11
    assert primary.loc["two_curves_diff", "decision"] == "no clear difference"
    seeds = seed_table(effects)
    assert seeds["n_seeds"].eq(3).all()
    verdict = c2_verdict(cells, seeds)
    # One advantage cell out of two testable gate cells here: at least half.
    assert verdict["outcome"] == "UNSUPPORTED"
    assert verdict["quantum_advantage_cells"] == 1


def test_unstable_seed_effects_make_the_outcome_unresolved():
    rng = np.random.default_rng(2)
    rows = _rows(DATASETS, [0], {"friedman": -0.5}, rng)
    # The Friedman seed dataset flips to a classical advantage in seed 2.
    seeded = pd.concat(
        [
            _rows([("friedman", 5, "regression", "KRR")], [1], {"friedman": -0.5}, rng),
            _rows([("friedman", 5, "regression", "KRR")], [2], {"friedman": 0.5}, rng),
            _rows([("two_curves_diff", 13, "classification", "SVC")], [1, 2], {}, rng),
        ],
        ignore_index=True,
    )
    # Study indices only need to be unique within a seed offset and pool.
    effects = effects_table(score_pools(pd.concat([rows, seeded], ignore_index=True)))
    verdict = c2_verdict(cell_table(effects), seed_table(effects))
    assert verdict["outcome"] == "UNRESOLVED"
    assert {"family": "friedman", "method": "KRR", "system": "gate FQK"} in verdict[
        "flagged_cells"
    ]


def test_partial_pools_are_rejected():
    rng = np.random.default_rng(3)
    rows = _rows([("friedman", 5, "regression", "KRR")], [0], {}, rng)
    with pytest.raises(ValueError, match="planned 72"):
        score_pools(rows.drop(rows[rows["system"] == "gate FQK"].index[:1]))
