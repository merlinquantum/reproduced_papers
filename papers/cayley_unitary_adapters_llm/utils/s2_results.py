"""Load S2 sweep and run artifacts and compute their summary statistics.

Every number comes from structured artifacts (``sweep_status.json``,
``summary.json``, ``metrics.json``); nothing is parsed from logs. Shared by
``report_s2_statistics.py`` and the ``plot_s2_*.py`` scripts.
"""

from __future__ import annotations

import json
import math
import statistics
from pathlib import Path

from scipy import stats as scipy_stats

# Paper ED Table 2 (SmolLM2 compressed backbone, WikiText-2 word PPL).
PAPER_CONTROLS_BASELINE = 35.21
PAPER_CONTROLS = {
    "identity": 35.27,
    "signed_permutation": 35.27,
    "random_gaussian": 38.38,
    "random_orthogonal": 38.93,
    "random_permutation": 41.59,
}
PAPER_TRAINED_CAYLEY_LAYER9 = 34.89  # ED Table 2, "Learned Cayley (ours)"

SCOPE_LABEL = (
    "partial RED-tier run · preliminary (1 training seed) · substitute backbone"
)


def _read_json(path: Path) -> dict:
    with path.open() as handle:
        return json.load(handle)


def load_sweep_runs(sweep_dir: Path) -> list[dict]:
    """Return one record per completed sweep run, joined with its candidate fields.

    Parameters
    ----------
    sweep_dir : pathlib.Path
        Sweep directory holding ``sweep_status.json`` and ``summary.json``.

    Returns
    -------
    list of dict
        Keys: ``candidate``, ``fields`` (candidate fields from the spec),
        ``metrics`` (the run's ``metrics.json``) and ``run_dir``.

    Raises
    ------
    ValueError
        If the sweep is not complete or a listed run lacks a metric file.
    """
    status = _read_json(sweep_dir / "sweep_status.json")
    summary = _read_json(sweep_dir / "summary.json")
    if not summary["complete_sweep"]:
        raise ValueError(f"{sweep_dir} is not a complete sweep")
    fields_by_candidate = {row["candidate"]: row["fields"] for row in summary["rows"]}
    records = []
    for run in status["runs"]:
        if run["status"] != "COMPLETED":
            raise ValueError(
                f"{sweep_dir}: run {run['candidate']} has status {run['status']}"
            )
        metrics_path = sweep_dir / run["metrics_path"]
        records.append(
            {
                "candidate": run["candidate"],
                "fields": fields_by_candidate[run["candidate"]],
                "metrics": _read_json(metrics_path),
                "run_dir": metrics_path.parent,
            }
        )
    return records


def load_run_metrics(run_dir: Path) -> dict:
    """Return a single run's ``metrics.json``."""
    return _read_json(run_dir / "metrics.json")


def word_ppl(metrics: dict, phase: str, split: str) -> float:
    """Return the WikiText word perplexity of ``phase`` (before/after_training) on ``split``."""
    return metrics[phase][f"wikitext_{split}"]["word_perplexity"]


def mean_sd_ci(values: list[float], confidence: float = 0.95) -> dict:
    """Return n, mean, sample s.d. and a two-sided Student-t confidence interval."""
    count = len(values)
    mean = statistics.fmean(values)
    if count < 2:
        return {"n": count, "mean": mean, "sd": None, "ci_low": None, "ci_high": None}
    sd = statistics.stdev(values)
    half_width = (
        scipy_stats.t.ppf(0.5 + confidence / 2, count - 1) * sd / math.sqrt(count)
    )
    return {
        "n": count,
        "mean": mean,
        "sd": sd,
        "ci_low": mean - half_width,
        "ci_high": mean + half_width,
    }


def control_statistics(sweep_dir: Path) -> dict:
    """Per control kind: PPL statistics, change vs the untrained backbone, paper reference.

    Control runs have no training, and their ``before_training`` evaluation
    already includes the fixed map, so the backbone value is the identity
    control's PPL (the identity map leaves the layer unchanged). A one-sample
    t-test against that value is reported for kinds with at least two fixed
    seeds.
    """
    records = load_sweep_runs(sweep_dir)
    identity_values = [
        word_ppl(r["metrics"], "after_training", "test")
        for r in records
        if r["fields"]["kind"] == "identity"
    ]
    if len(identity_values) != 1:
        raise ValueError(
            f"expected exactly one identity control, found {len(identity_values)}"
        )
    backbone = identity_values[0]
    values_by_kind: dict[str, list[float]] = {}
    for record in records:
        kind = record["fields"]["kind"]
        values_by_kind.setdefault(kind, []).append(
            word_ppl(record["metrics"], "after_training", "test")
        )
    kinds = {}
    for kind, values in values_by_kind.items():
        summary = mean_sd_ci(values)
        summary["values"] = values
        summary["relative_change"] = summary["mean"] / backbone - 1
        if len(values) >= 2:
            summary["t_test_vs_backbone_p"] = float(
                scipy_stats.ttest_1samp(values, backbone).pvalue
            )
        summary["paper_ppl"] = PAPER_CONTROLS[kind]
        summary["paper_relative_change"] = (
            PAPER_CONTROLS[kind] / PAPER_CONTROLS_BASELINE - 1
        )
        kinds[kind] = summary
    return {"backbone_test_ppl": backbone, "kinds": kinds}


def lr_tuning_statistics(sweep_dir: Path) -> dict:
    """Per method and learning rate: validation PPL after training and its change vs untrained."""
    records = load_sweep_runs(sweep_dir)
    rows = []
    for record in records:
        before = word_ppl(record["metrics"], "before_training", "validation")
        after = word_ppl(record["metrics"], "after_training", "validation")
        heldout = record["metrics"]["training"]["heldout"]
        rows.append(
            {
                "candidate": record["candidate"],
                "method": record["fields"]["method"],
                "lr": record["fields"]["lr"],
                "before": before,
                "after": after,
                "relative_change": after / before - 1,
                "heldout_ce_first": heldout[0]["heldout_ce"],
                "heldout_ce_last": heldout[-1]["heldout_ce"],
            }
        )
    rows.sort(key=lambda row: (row["method"], row["lr"]))
    changes = [row["relative_change"] for row in rows]
    return {
        "rows": rows,
        "relative_change_min": min(changes),
        "relative_change_max": max(changes),
        "after_sd_all_runs": statistics.stdev(row["after"] for row in rows),
    }


def learning_curve_statistics(run_dir: Path) -> dict:
    """Learning-curve summary: points, final change, least-squares slope with 95% CI."""
    metrics = load_run_metrics(run_dir)
    before = word_ppl(metrics, "before_training", "validation")
    after = word_ppl(metrics, "after_training", "validation")
    curve = metrics["learning_curve"]
    steps = [point["step"] for point in curve]
    ppls = [point["wikitext_validation_word_ppl"] for point in curve]
    fit = scipy_stats.linregress(steps, ppls)
    t_critical = scipy_stats.t.ppf(0.975, len(steps) - 2)
    heldout = metrics["training"]["heldout"]
    return {
        "before": before,
        "after": after,
        "relative_change": after / before - 1,
        "curve": [{"step": s, "ppl": p} for s, p in zip(steps, ppls, strict=True)],
        "curve_min": min(ppls),
        "curve_max": max(ppls),
        "slope_per_100_steps": fit.slope * 100,
        "slope_ci95_per_100_steps": [
            (fit.slope - t_critical * fit.stderr) * 100,
            (fit.slope + t_critical * fit.stderr) * 100,
        ],
        "heldout": heldout,
        "heldout_ce_drop": heldout[0]["heldout_ce"] - heldout[-1]["heldout_ce"],
        "tokens_seen": metrics["training"]["tokens_seen"],
        "optimizer_steps": metrics["training"]["optimizer_steps"],
        "tokens_per_second": metrics["training"]["tokens_per_second"],
    }
