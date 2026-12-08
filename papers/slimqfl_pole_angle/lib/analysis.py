"""Sweep expansion, verification, aggregation and selection.

A sweep plan (JSON, under ``utils/sweep_plans/``) lists groups of runs. Each
group names an experiment config, a grid of dotted-path overrides and the
seeds. A *candidate* is one experiment config plus one point of the grid (plus
the plan's fixed overrides); every candidate runs once per seed.

Every number reported by this module is read from the structured
``metrics.json`` artifacts referenced by ``sweep_status.json``; logs are never
parsed for results.

Copied from ``papers/sqfl_satellite_ground/lib/analysis.py`` (same repository,
same author workflow) and adapted: the secondary endpoint is the mean test
accuracy over the last 10 rounds (proxy decision D8), and paired comparisons
also report a 95 % t-interval.
"""

from __future__ import annotations

import copy
import hashlib
import itertools
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

PROJECT_DIR = Path(__file__).resolve().parents[1]
REQUIRED_PLAN_KEYS = (
    "sweep_id",
    "purpose",
    "metric",
    "direction",
    "split",
    "checkpoint",
    "aggregation",
    "tie_tolerance",
    "selection",
    "groups",
)


def load_plan(path: Path) -> dict[str, Any]:
    """Load and validate a sweep plan.

    Parameters
    ----------
    path : pathlib.Path
        Plan JSON file.

    Returns
    -------
    dict
        The parsed plan.

    Raises
    ------
    KeyError
        If a required plan key is missing.
    ValueError
        If the metric direction or selection kind is unknown.
    """
    plan = json.loads(Path(path).read_text(encoding="utf-8"))
    missing = [key for key in REQUIRED_PLAN_KEYS if key not in plan]
    if missing:
        raise KeyError(f"Sweep plan {path} is missing keys: {missing}")
    if plan["direction"] not in ("maximize", "minimize"):
        raise ValueError(f"Unknown direction '{plan['direction']}'")
    if plan["selection"]["kind"] not in ("argbest", "none"):
        raise ValueError(f"Unknown selection kind '{plan['selection']['kind']}'")
    return plan


def expand_plan(plan: dict[str, Any]) -> list[dict[str, Any]]:
    """Expand a plan into its planned runs, one per (candidate, seed).

    Parameters
    ----------
    plan : dict
        Validated sweep plan.

    Returns
    -------
    list of dict
        Each item has ``candidate`` (dict: ``config`` plus dotted overrides),
        ``label`` (stable string), ``candidate_index``, ``seed`` and
        ``repetition`` (index of the seed within its group).

    Raises
    ------
    ValueError
        If two planned runs share a candidate and seed.
    """
    fixed = plan.get("fixed_overrides", {})
    planned: list[dict[str, Any]] = []
    labels: dict[str, int] = {}
    for group in plan["groups"]:
        grid = group.get("grid", {})
        paths = list(grid)
        for point in itertools.product(*(grid[path] for path in paths)):
            candidate = {"config": group["config"], **fixed}
            candidate.update(group.get("overrides", {}))
            candidate.update(dict(zip(paths, point)))
            label = candidate_label(candidate)
            if label in labels:
                raise ValueError(f"Duplicate candidate in plan: {label}")
            labels[label] = len(labels)
            for repetition, seed in enumerate(group["seeds"]):
                planned.append(
                    {
                        "candidate": candidate,
                        "label": label,
                        "candidate_index": labels[label],
                        "seed": int(seed),
                        "repetition": repetition,
                    }
                )
    keys = [(run["label"], run["seed"]) for run in planned]
    if len(set(keys)) != len(keys):
        raise ValueError("Plan contains duplicate (candidate, seed) pairs")
    return planned


def candidate_label(candidate: dict[str, Any]) -> str:
    """Return a stable, readable label for a candidate."""
    config_stem = Path(candidate["config"]).stem
    overrides = [
        f"{path}={candidate[path]}" for path in sorted(candidate) if path != "config"
    ]
    return " ".join([config_stem, *overrides])


def set_dotted(cfg: dict[str, Any], dotted_path: str, value: Any) -> None:
    """Set ``cfg[a][b][c] = value`` for ``dotted_path = "a.b.c"``."""
    node = cfg
    *parents, leaf = dotted_path.split(".")
    for key in parents:
        node = node.setdefault(key, {})
    node[leaf] = value


def get_dotted(cfg: dict[str, Any], dotted_path: str) -> Any:
    """Return ``cfg[a][b][c]`` for ``dotted_path = "a.b.c"``."""
    node = cfg
    for key in dotted_path.split("."):
        node = node[key]
    return node


def deep_merge(base: dict[str, Any], overlay: dict[str, Any]) -> dict[str, Any]:
    """Return ``base`` recursively updated by ``overlay`` (inputs unchanged)."""
    merged = copy.deepcopy(base)
    for key, value in overlay.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def candidate_overlay(candidate: dict[str, Any]) -> dict[str, Any]:
    """Return the overlay config of a candidate: its experiment config plus overrides."""
    overlay = json.loads(
        (PROJECT_DIR / candidate["config"]).read_text(encoding="utf-8")
    )
    for path, value in candidate.items():
        if path != "config":
            set_dotted(overlay, path, value)
    return overlay


def code_fingerprint() -> str:
    """Return a SHA-256 over the paper's ``lib/*.py`` and ``configs/*.json``.

    The working tree is not committed during the reproduction, so the Git
    commit alone does not identify the code. Runs are comparable only if this
    fingerprint is the same at the start and the end of their sweep.
    """
    digest = hashlib.sha256()
    files = sorted(PROJECT_DIR.glob("lib/*.py")) + sorted(
        PROJECT_DIR.glob("configs/*.json")
    )
    for path in files:
        digest.update(str(path.relative_to(PROJECT_DIR)).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _sample_std(values: list[float]) -> float:
    return float(np.std(values, ddof=1)) if len(values) > 1 else float("nan")


def load_sweep_runs(sweep_dir: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Read ``sweep_status.json`` and the metrics of every completed run.

    Parameters
    ----------
    sweep_dir : pathlib.Path
        Sweep directory written by ``utils/run_sweep.py``.

    Returns
    -------
    tuple
        The parsed sweep status and one record per ``COMPLETED`` run with
        ``label``, ``candidate``, ``seed``, ``metrics`` and ``snapshot``.

    Raises
    ------
    ValueError
        If a completed run has an unreadable metrics file or a hash mismatch.
    """
    sweep_dir = Path(sweep_dir)
    status = json.loads((sweep_dir / "sweep_status.json").read_text(encoding="utf-8"))
    records = []
    for run in status["runs"]:
        if run["status"] != "COMPLETED":
            continue
        run_dir = sweep_dir / run["run_dir"]
        metrics_path = sweep_dir / run["metrics_path"]
        run_status = json.loads(
            (run_dir / "run_status.json").read_text(encoding="utf-8")
        )
        actual_hash = hashlib.sha256(metrics_path.read_bytes()).hexdigest()
        if actual_hash != run_status["metrics_sha256"]:
            raise ValueError(f"{metrics_path} does not match its recorded SHA-256")
        records.append(
            {
                "run_id": run["run_id"],
                "label": candidate_label(run["candidate"]),
                "candidate": run["candidate"],
                "seed": run["seed"],
                "metrics": json.loads(metrics_path.read_text(encoding="utf-8")),
                "snapshot": json.loads(
                    (sweep_dir / run["config_path"]).read_text(encoding="utf-8")
                ),
                "code": run_status["code"],
            }
        )
    return status, records


def _check_comparability(
    status: dict[str, Any], records: list[dict[str, Any]]
) -> list[str]:
    problems = []
    commits = {record["code"]["commit"] for record in records}
    if len(commits) > 1:
        problems.append(f"runs come from different commits: {sorted(commits)}")
    start_fp = status.get("code_fingerprint_start")
    end_fp = status.get("code_fingerprint_end")
    if start_fp is None or start_fp != end_fp:
        problems.append("code fingerprint changed during the sweep (or is missing)")
    for record in records:
        snapshot = record["snapshot"]
        if snapshot["seed"] != record["seed"]:
            problems.append(f"{record['run_id']}: snapshot seed differs from plan")
        for path, value in record["candidate"].items():
            if path != "config" and get_dotted(snapshot, path) != value:
                problems.append(
                    f"{record['run_id']}: snapshot {path} differs from plan"
                )
    return problems


def summarize_sweep(sweep_dir: Path) -> dict[str, Any]:
    """Verify coverage and comparability, aggregate per candidate and select.

    Parameters
    ----------
    sweep_dir : pathlib.Path
        Sweep directory holding ``plan.json`` and ``sweep_status.json``.

    Returns
    -------
    dict
        ``rows`` (one per planned candidate: counts, mean and sample std of the
        plan metric, of the final test accuracy and of the last-10 mean test
        accuracy, per-seed values), ``coverage_complete``, ``comparable``,
        ``problems``, ``verdict`` (``COMPLETE SWEEP`` or ``PARTIAL SWEEP``),
        ``selection`` and the plan's rule fields.
    """
    sweep_dir = Path(sweep_dir)
    plan = json.loads((sweep_dir / "plan.json").read_text(encoding="utf-8"))
    planned = expand_plan(plan)
    status, records = load_sweep_runs(sweep_dir)
    metric = plan["metric"]

    problems = _check_comparability(status, records)
    observed: dict[tuple[str, int], dict[str, Any]] = {}
    for record in records:
        key = (record["label"], record["seed"])
        if key in observed:
            problems.append(f"duplicate completed run for {key}")
        observed[key] = record
        for name in (metric, "final_test_accuracy", "last10_mean_test_accuracy"):
            if not math.isfinite(float(record["metrics"][name])):
                problems.append(f"{record['run_id']}: non-finite {name}")
    planned_keys = {(run["label"], run["seed"]) for run in planned}
    missing = sorted(planned_keys - set(observed))
    unexpected = sorted(set(observed) - planned_keys)
    if unexpected:
        problems.append(f"runs not in the plan: {unexpected}")

    rows = []
    seen_labels: list[str] = []
    for run in planned:
        if run["label"] not in seen_labels:
            seen_labels.append(run["label"])
    for label in seen_labels:
        label_runs = [run for run in planned if run["label"] == label]
        found = [
            observed[(label, run["seed"])]
            for run in label_runs
            if (label, run["seed"]) in observed
        ]
        values = {
            name: [float(rec["metrics"][name]) for rec in found]
            for name in (metric, "final_test_accuracy", "last10_mean_test_accuracy")
        }
        rows.append(
            {
                "label": label,
                "candidate": label_runs[0]["candidate"],
                "successful_runs": len(found),
                "expected_runs": len(label_runs),
                "seeds": [rec["seed"] for rec in found],
                "metric_mean": float(np.mean(values[metric]))
                if found
                else float("nan"),
                "metric_std": _sample_std(values[metric]),
                "metric_values": values[metric],
                "test_mean": float(np.mean(values["final_test_accuracy"]))
                if found
                else float("nan"),
                "test_std": _sample_std(values["final_test_accuracy"]),
                "test_values": values["final_test_accuracy"],
                "last10_test_mean": float(np.mean(values["last10_mean_test_accuracy"]))
                if found
                else float("nan"),
                "last10_test_std": _sample_std(values["last10_mean_test_accuracy"]),
                "status": "COMPLETE" if len(found) == len(label_runs) else "PARTIAL",
            }
        )

    coverage_complete = not missing and not unexpected
    comparable = not problems
    verdict = "COMPLETE SWEEP" if coverage_complete and comparable else "PARTIAL SWEEP"
    summary = {
        "sweep_id": plan["sweep_id"],
        "metric": metric,
        "direction": plan["direction"],
        "split": plan["split"],
        "checkpoint": plan["checkpoint"],
        "aggregation": plan["aggregation"],
        "tie_tolerance": plan["tie_tolerance"],
        "expected_runs": len(planned),
        "successful_runs": len(records),
        "missing_runs": [list(key) for key in missing],
        "coverage_complete": coverage_complete,
        "comparable": comparable,
        "problems": problems,
        "verdict": verdict,
        "rows": rows,
        "selection": select_candidate(plan, rows, verdict),
    }
    return summary


def _matches(candidate: dict[str, Any], candidate_filter: dict[str, Any]) -> bool:
    return all(candidate.get(path) == value for path, value in candidate_filter.items())


def select_candidate(
    plan: dict[str, Any], rows: list[dict[str, Any]], verdict: str
) -> dict[str, Any]:
    """Apply the plan's predeclared selection rule to the aggregated rows.

    The best aggregate is found at full precision; every candidate within
    ``tie_tolerance`` of it is reported as tied, and the plan's ordered
    ``tie_break`` preferences pick the selected one among the tied.

    Returns
    -------
    dict
        ``kind``, ``best_label``, ``tied_labels``, ``selected_label`` and
        ``selected_candidate`` (``None`` when the sweep is partial or the
        selection kind is ``none``), plus a ``note``.
    """
    rule = plan["selection"]
    if rule["kind"] == "none":
        return {
            "kind": "none",
            "selected_label": None,
            "selected_candidate": None,
            "note": "report-only sweep; no selection rule",
        }
    eligible = [
        row
        for row in rows
        if _matches(row["candidate"], rule.get("candidate_filter", {}))
        and row["status"] == "COMPLETE"
    ]
    sign = 1.0 if plan["direction"] == "maximize" else -1.0
    best = max(eligible, key=lambda row: sign * row["metric_mean"])
    tolerance = float(plan["tie_tolerance"])
    tied = [
        row
        for row in eligible
        if sign * (best["metric_mean"] - row["metric_mean"]) <= tolerance
    ]

    def preference_key(row: dict[str, Any]) -> tuple:
        key = []
        for preference in rule.get("tie_break", []):
            value = row["candidate"][preference["path"]]
            prefer = preference["prefer"]
            if prefer == "min":
                key.append(value)
            elif prefer == "max":
                key.append(-value)
            else:
                key.append(0 if value == prefer else 1)
        key.append(-sign * row["metric_mean"])
        return tuple(key)

    selected = min(tied, key=preference_key)
    is_valid = verdict == "COMPLETE SWEEP"
    return {
        "kind": "argbest",
        "candidate_filter": rule.get("candidate_filter", {}),
        "best_label": best["label"],
        "best_metric_mean": best["metric_mean"],
        "tied_labels": [row["label"] for row in tied],
        "selected_label": selected["label"] if is_valid else None,
        "selected_candidate": selected["candidate"] if is_valid else None,
        "highest_observed_label": selected["label"],
        "note": (
            "selected by the predeclared rule"
            if is_valid
            else "PARTIAL SWEEP: no selection; highest observed aggregate only"
        ),
    }


def summary_markdown(summary: dict[str, Any]) -> str:
    """Render a sweep summary as a Markdown table plus verdict lines."""
    lines = [
        f"Sweep `{summary['sweep_id']}`: {summary['verdict']} "
        f"({summary['successful_runs']}/{summary['expected_runs']} runs). "
        f"Metric `{summary['metric']}` ({summary['direction']}, {summary['split']}, "
        f"{summary['checkpoint']}), {summary['aggregation']}, tie tolerance "
        f"{summary['tie_tolerance']}.",
        "",
        "| Candidate | Successful runs | Expected runs | Metric mean | Metric std | "
        "Test acc mean | Test acc std | Status |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in summary["rows"]:
        lines.append(
            f"| {row['label']} | {row['successful_runs']} | {row['expected_runs']} | "
            f"{row['metric_mean']:.4f} | {row['metric_std']:.4f} | "
            f"{row['test_mean']:.4f} | {row['test_std']:.4f} | {row['status']} |"
        )
    selection = summary["selection"]
    lines.append("")
    if selection["kind"] == "argbest":
        lines.append(f"Tied within tolerance: {selection['tied_labels']}")
        lines.append(f"Selected: {selection['selected_label']} ({selection['note']})")
    if summary["problems"]:
        lines.append(f"Problems: {summary['problems']}")
    return "\n".join(lines) + "\n"


def paired_comparison(
    values_a: dict[int, float], values_b: dict[int, float]
) -> dict[str, Any]:
    """Paired comparison of two methods over shared seeds (A minus B).

    Parameters
    ----------
    values_a, values_b : dict
        Metric value per seed for methods A and B.

    Returns
    -------
    dict
        ``n``, ``mean_difference``, ``std_difference``, two-sided paired
        t-test ``t_pvalue``, Wilcoxon signed-rank ``wilcoxon_pvalue``
        (exact; with 5 seeds the smallest attainable two-sided p is 0.0625),
        the 95 % t-interval ``ci95_low``/``ci95_high`` of the mean difference
        and the number of seeds with a positive difference.

    Raises
    ------
    ValueError
        If the two methods do not share the same seeds.
    """
    if set(values_a) != set(values_b):
        raise ValueError(
            f"Paired comparison needs the same seeds: {sorted(values_a)} vs {sorted(values_b)}"
        )
    seeds = sorted(values_a)
    differences = np.array([values_a[s] - values_b[s] for s in seeds])
    result = {
        "n": len(seeds),
        "mean_difference": float(differences.mean()),
        "std_difference": _sample_std(differences.tolist()),
        "t_pvalue": float("nan"),
        "wilcoxon_pvalue": float("nan"),
        "ci95_low": float("nan"),
        "ci95_high": float("nan"),
        "positive_seeds": int(np.sum(differences > 0)),
    }
    if len(seeds) > 1:
        half_width = float(
            stats.t.ppf(0.975, len(seeds) - 1)
            * _sample_std(differences.tolist())
            / math.sqrt(len(seeds))
        )
        result["ci95_low"] = result["mean_difference"] - half_width
        result["ci95_high"] = result["mean_difference"] + half_width
    if len(seeds) > 1 and np.any(differences != 0):
        result["t_pvalue"] = float(
            stats.ttest_rel(
                [values_a[s] for s in seeds], [values_b[s] for s in seeds]
            ).pvalue
        )
        result["wilcoxon_pvalue"] = float(stats.wilcoxon(differences).pvalue)
    return result
