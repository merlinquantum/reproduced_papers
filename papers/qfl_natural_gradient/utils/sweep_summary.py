"""Independent summary and selection for a finished sweep.

Reads only the structured artifacts (``sweep_status.json`` and each run's
``metrics.json``); it never parses logs. It compares the planned
candidate-by-seed matrix with the observed one, aggregates the declared metrics
per candidate and applies the plan's selection rule at full precision.

Usage: ``python utils/sweep_summary.py <sweep_dir>``.
"""

from __future__ import annotations

import csv
import json
import math
import statistics
import sys
from itertools import product
from pathlib import Path


def expand_candidates(plan: dict) -> list[dict]:
    """Candidate dictionaries (leaf name -> value) of a plan, from ``candidates`` or ``grid``.

    Parameters
    ----------
    plan : dict
        Sweep plan with either an explicit ``candidates`` list of dotted-key
        dictionaries or a ``grid`` of dotted key to value list.

    Returns
    -------
    list[dict]
        One dictionary per candidate keyed by the last path component, for
        example ``{"optimizer": "adam", "lr": 0.03}``.

    Raises
    ------
    KeyError
        If the plan has neither ``candidates`` nor ``grid``.
    """
    if "candidates" in plan:
        raw = plan["candidates"]
    elif "grid" in plan:
        keys = list(plan["grid"])
        raw = [
            dict(zip(keys, values))
            for values in product(*(plan["grid"][k] for k in keys))
        ]
    else:
        raise KeyError("Sweep plan needs 'candidates' or 'grid'")
    return [{key.split(".")[-1]: value for key, value in item.items()} for item in raw]


def _lookup(tree: dict, dotted: str):
    node = tree
    for part in dotted.split("."):
        node = node[part]
    return node


def _stats(values: list[float]) -> dict:
    return {
        "mean": statistics.fmean(values),
        "std": statistics.stdev(values) if len(values) > 1 else 0.0,
        "n": len(values),
    }


def summarize(sweep_dir: Path) -> dict:
    """Build the sweep summary, write ``summary.json`` and ``summary.csv`` and return it.

    Parameters
    ----------
    sweep_dir : pathlib.Path
        Sweep directory holding ``plan.json`` and ``sweep_status.json``.

    Returns
    -------
    dict
        Coverage check, per-candidate aggregates and, when the plan declares a
        selection rule, the selected and tied candidates per group.

    Raises
    ------
    FileNotFoundError
        If the plan or the sweep status is missing.
    """
    sweep_dir = Path(sweep_dir)
    plan = json.loads((sweep_dir / "plan.json").read_text())
    status = json.loads((sweep_dir / "sweep_status.json").read_text())
    candidates = expand_candidates(plan)
    seeds = list(plan["seeds"])
    planned = {(json.dumps(c, sort_keys=True), s) for c in candidates for s in seeds}

    observed, problems, per_candidate = set(), [], {}
    for run in status["runs"]:
        key = (json.dumps(run["candidate"], sort_keys=True), run["seed"])
        if run["status"] != "COMPLETED":
            problems.append(f"{run['run_id']}: status {run['status']}")
            continue
        metrics = json.loads((sweep_dir / run["metrics_path"]).read_text())
        values = {}
        for name in plan["report_metrics"]:
            value = _lookup(metrics, name)
            if value is None or not math.isfinite(value):
                problems.append(f"{run['run_id']}: non-finite {name}")
            values[name] = value
        if key in observed:
            problems.append(f"{run['run_id']}: duplicate result")
        if any(v is None or not math.isfinite(v) for v in values.values()):
            continue
        observed.add(key)
        per_candidate.setdefault(key[0], []).append(values)

    rows = []
    for candidate in candidates:
        label = json.dumps(candidate, sort_keys=True)
        results = per_candidate.get(label, [])
        row = {
            "candidate": candidate,
            "successful_runs": len(results),
            "expected_runs": len(seeds),
            "metrics": {
                name: _stats([r[name] for r in results])
                for name in plan["report_metrics"]
                if results
            },
        }
        row["status"] = "COMPLETE" if len(results) == len(seeds) else "PARTIAL"
        rows.append(row)

    complete = observed == planned and not problems
    summary = {
        "sweep_id": plan["sweep_id"],
        "verdict": "COMPLETE SWEEP" if complete else "PARTIAL SWEEP",
        "coverage": {
            "expected": len(planned),
            "observed": len(observed),
            "missing": sorted(f"{c} seed {s}" for c, s in planned - observed),
            "problems": problems,
        },
        "candidates": rows,
        "selection": None,
    }
    rule = plan.get("selection")
    if rule:
        summary["selection"] = _select(rows, rule, complete)
    (sweep_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n"
    )
    _write_csv(sweep_dir / "summary.csv", rows, plan["report_metrics"])
    return summary


def _select(rows: list[dict], rule: dict, complete: bool) -> dict:
    metric, tolerance = rule["metric"], rule["tie_tolerance"]
    breaker = rule["tie_breaker"]["metric"]
    sign = 1 if rule["direction"] == "maximize" else -1
    groups: dict[str, list[dict]] = {}
    for row in rows:
        if row["successful_runs"] == 0:
            continue
        group = json.dumps(
            {k: row["candidate"][k] for k in rule["group_by"]}, sort_keys=True
        )
        groups.setdefault(group, []).append(row)
    selected = {}
    for group, members in groups.items():
        best = max(sign * m["metrics"][metric]["mean"] for m in members)
        tied = [
            m
            for m in members
            if best - sign * m["metrics"][metric]["mean"] <= tolerance
        ]
        chosen = min(tied, key=lambda m: m["metrics"][breaker]["mean"])
        selected[group] = {
            "selected": chosen["candidate"],
            "tied_candidates": [m["candidate"] for m in tied],
            "selection_metric_mean": chosen["metrics"][metric]["mean"],
            "wording": "selected candidate"
            if complete
            else "highest observed aggregate (partial sweep)",
        }
    return {"rule": rule, "groups": selected}


def _write_csv(path: Path, rows: list[dict], metric_names: list[str]) -> None:
    candidate_keys = sorted({k for row in rows for k in row["candidate"]})
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        header = [*candidate_keys, "successful_runs", "expected_runs", "status"]
        for name in metric_names:
            header += [f"{name}.mean", f"{name}.std"]
        writer.writerow(header)
        for row in rows:
            line = [row["candidate"].get(k) for k in candidate_keys]
            line += [row["successful_runs"], row["expected_runs"], row["status"]]
            for name in metric_names:
                stats = row["metrics"].get(name)
                line += [stats["mean"], stats["std"]] if stats else ["", ""]
            writer.writerow(line)


if __name__ == "__main__":
    result = summarize(Path(sys.argv[1]))
    print(
        result["verdict"],
        json.dumps(result["selection"], indent=1) if result["selection"] else "",
    )
