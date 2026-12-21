"""Paired statistics over run records, implementing the predeclared decision rules.

The fair-baseline plan, fixed before any result, sets two rules:

* the unit of comparison is a (customer x realization) pair. Stochastic models are
  first averaged over their model seeds within each pair;
* a difference counts only if |mean paired MAE difference| > 2 SE over those pairs,
  and an improvement is ``1 - MAE_a / MAE_b`` with a paired-bootstrap 95% CI.
"""

from __future__ import annotations

import math

import numpy as np

UNIT_KEYS = {
    "kqrc_benchmark": ("triplet", "window", "customer_index"),
    "qgp_groups": ("group", "window", "customer_position"),
    "qgp_utility": ("group", "window", "customer_position"),
}


def unit_errors(
    records: list, model: str, unit_keys: tuple, metric: str = "mae", **filters
) -> dict:
    """Seed-averaged error of one model per comparison unit.

    Parameters
    ----------
    records : list of dict
        Rows of ``records.json``.
    model : str
        Model name to select.
    unit_keys : tuple of str
        Record keys that identify one comparison unit (customer x realization).
    metric : str
        Record field to average. Default value is ``"mae"``.
    **filters
        Extra ``key=value`` equality filters (for example ``triplet="B"``).

    Returns
    -------
    dict
        Unit key tuple -> mean of ``metric`` over the model seeds of that unit.
    """
    by_unit: dict = {}
    for row in records:
        if row["model"] != model or any(row[k] != v for k, v in filters.items()):
            continue
        by_unit.setdefault(tuple(row[k] for k in unit_keys), []).append(row[metric])
    return {key: float(np.mean(values)) for key, values in by_unit.items()}


def paired_comparison(
    errors_a: dict, errors_b: dict, n_boot: int = 10000, seed: int = 0
) -> dict:
    """Compare model a against model b on their shared units (a - b; negative = a better).

    Parameters
    ----------
    errors_a, errors_b : dict
        Outputs of :func:`unit_errors` for the two models.
    n_boot : int
        Paired-bootstrap resamples for the improvement CI. Default value is 10000.
    seed : int
        Bootstrap seed. Default value is 0.

    Returns
    -------
    dict
        Means, the paired difference with its SE, the 2-SE verdict
        (``"a better"``, ``"b better"`` or ``"tie"``), and the improvement
        ``1 - mean_a / mean_b`` with a 95% percentile bootstrap CI.

    Raises
    ------
    ValueError
        If the two models do not cover exactly the same units.
    """
    if set(errors_a) != set(errors_b):
        raise ValueError("paired comparison needs the same units for both models")
    keys = sorted(errors_a)
    a = np.array([errors_a[k] for k in keys])
    b = np.array([errors_b[k] for k in keys])
    diff = a - b
    se = float(diff.std(ddof=1) / math.sqrt(len(diff)))
    mean_diff = float(diff.mean())
    if abs(mean_diff) > 2 * se:
        verdict = "a better" if mean_diff < 0 else "b better"
    else:
        verdict = "tie"
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(keys), size=(n_boot, len(keys)))
    boot = 1 - a[idx].mean(1) / b[idx].mean(1)
    return {
        "n_units": len(keys),
        "mean_a": float(a.mean()),
        "mean_b": float(b.mean()),
        "mean_diff": mean_diff,
        "se_diff": se,
        "verdict_2se": verdict,
        "improvement": float(1 - a.mean() / b.mean()),
        "improvement_ci95": [
            float(np.percentile(boot, 2.5)),
            float(np.percentile(boot, 97.5)),
        ],
    }


def model_summary(errors: dict) -> dict:
    """Mean, SE and count of seed-averaged unit errors."""
    values = np.array(list(errors.values()))
    return {
        "mean": float(values.mean()),
        "se": float(values.std(ddof=1) / math.sqrt(len(values)))
        if len(values) > 1
        else None,
        "n_units": len(values),
    }


def per_horizon_mae(records: list, model: str, **filters) -> list:
    """Mean absolute error per forecast horizon over all matching rows (seeds included)."""
    rows = [
        r["abs_error_per_horizon"]
        for r in records
        if r["model"] == model and all(r[k] == v for k, v in filters.items())
    ]
    return np.mean(np.array(rows), axis=0).tolist()
