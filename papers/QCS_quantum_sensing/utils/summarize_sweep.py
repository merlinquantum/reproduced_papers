"""Build or verify a sweep summary from the structured run artifacts.

Usage::

    python papers/QCS_quantum_sensing/utils/summarize_sweep.py <sweep_dir> [--verify]

The summary is computed only from each run's ``metrics.json``, ``run_status.json``
and ``config_snapshot.json`` (never from logs). Per run it extracts:

``test_error_val_selected``
    Mean test error (%) of the ``top_k`` candidates ranked on the validation
    split (primary, leakage-free).
``validation_error_val_selected``
    Mean validation error (%) of those same candidates.
``test_error_authors``
    Mean test error (%) of the ``top_k`` candidates ranked on the test split
    (authors' notebook procedure; leaks test information).
``bayes_error_val_selected`` / ``bayes_error_authors``
    Mean exact Bayes error (%) of the same two candidate sets (single-qubit
    interval tasks only; the Fig. 2 metric).
``bayes_error_ramsey``
    Exact Bayes error (%) of the analytic Ramsey QS (evaluation-only runs).
``count_bayes_test_error`` / ``count_bayes_validation_error`` / ``mlp_test_error_same_models``
    Phase 5 control B-C34 (``count_bayes_postprocessing`` runs): mean over the
    re-evaluated models of the Bayes-optimal count read-out error (%), and the
    MLP test error (%) of the same models from the source run.

Each candidate is aggregated over its seeds as mean and sample standard deviation
(``ddof = 1``). The sweep is complete only when every planned (candidate, seed)
run completed, appears once, has finite metrics, used the planned configuration
and the code fingerprint recorded at sweep start.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

PAPER_DIR = Path(__file__).resolve().parents[1]
_COMPARED_SECTIONS = (
    "experiment",
    "task",
    "model",
    "training",
    "selection",
    "bayes",
    "source",
    "seed",
)


def _paper_code_fingerprint() -> str:
    digest = hashlib.sha256()
    for path in sorted([*PAPER_DIR.glob("lib/*.py"), PAPER_DIR / "cli.json"]):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def run_metrics(metrics: dict) -> dict[str, float]:
    """Scalar metrics of one run (see module docstring)."""
    if metrics["experiment"] == "ramsey_bayes_curve":
        return {
            f"bayes_error_ramsey_N{point['sensing_periods_N']}": point[
                "bayes_error_percent"
            ]
            for point in metrics["curve"]
        }
    if metrics["experiment"] == "count_bayes_postprocessing":
        summary = metrics["summary"]
        return {
            "count_bayes_test_error": float(
                summary["count_bayes_test_error_percent_mean"]
            ),
            "count_bayes_validation_error": float(
                summary["count_bayes_validation_error_percent_mean"]
            ),
            "mlp_test_error_same_models": float(summary["mlp_test_error_percent_mean"]),
        }
    validation = metrics["selection_on_validation"]
    authors = metrics["selection_on_test_authors"]
    candidates = metrics["candidates"]
    values = {
        "test_error_val_selected": validation["test_error_percent_mean"],
        "validation_error_val_selected": 100
        * (
            1
            - np.mean(
                [
                    candidates[i]["validation_accuracy"]
                    for i in validation["candidate_indices"]
                ]
            )
        ),
        "test_error_authors": authors["test_error_percent_mean"],
    }
    if "bayes_error_percent_mean" in validation:
        values["bayes_error_val_selected"] = validation["bayes_error_percent_mean"]
        values["bayes_error_authors"] = authors["bayes_error_percent_mean"]
    return {key: float(value) for key, value in values.items()}


def _aggregate(values: list[float]) -> dict:
    array = np.asarray(values, dtype=float)
    return {
        "mean": float(array.mean()),
        "std": float(array.std(ddof=1)) if array.size > 1 else None,
        "n": int(array.size),
        "values": [float(v) for v in array],
    }


def _select(plan: dict, table: dict, complete: bool) -> tuple[list[str], str]:
    rule = plan["selection"]
    if rule["rule"] == "none":
        return [], rule["reason"]
    if not complete:
        return [], "partial sweep: no selected candidate"
    metric, tolerance = rule["metric"], float(rule["tie_tolerance"])
    eligible = {
        name: row["metrics"][metric]["mean"]
        for name, row in table.items()
        if name in rule.get("eligible_candidates", table) and metric in row["metrics"]
    }
    best = (
        min(eligible.values())
        if rule["direction"] == "minimize"
        else max(eligible.values())
    )
    tied = [name for name, value in eligible.items() if abs(value - best) <= tolerance]
    return (
        tied,
        f"{rule['direction']} mean {metric}; candidates within {tolerance} are tied",
    )


def summarize(
    sweep_dir: Path,
    status: dict | None = None,
    write: bool = True,
    check_current_code: bool = True,
) -> dict:
    """Compute the sweep summary; write ``summary.json`` and ``summary.csv`` if ``write``.

    ``check_current_code`` compares the current paper code with the fingerprint
    recorded at sweep start. The coordinator uses it at sweep completion, which
    proves that the code did not change while the sweep ran. A later
    ``--verify`` recomputes the numbers from the stored artifacts, which do not
    depend on the current code, so it turns this check off and reports the
    fingerprint comparison separately.
    """
    sweep_dir = Path(sweep_dir)
    if status is None:
        status = json.loads(
            (sweep_dir / "sweep_status.json").read_text(encoding="utf-8")
        )
    plan = json.loads((sweep_dir / "plan.json").read_text(encoding="utf-8"))
    planned = {
        (candidate["name"], seed)
        for candidate in plan["candidates"]
        for seed in candidate.get("seeds", plan["seeds"])
    }
    fingerprint_ok = _paper_code_fingerprint() == status["code"]["paper_code_sha256"]
    problems: list[str] = []
    if check_current_code and not fingerprint_ok:
        problems.append("paper code changed since the sweep started")

    observed: dict[tuple[str, int], dict[str, float]] = {}
    commits = set()
    for run in status["runs"]:
        key = (run["candidate"], run["seed"])
        if run["status"] != "COMPLETED":
            problems.append(f"{key}: status {run['status']}")
            continue
        if key in observed:
            problems.append(f"{key}: duplicate completed run")
            continue
        run_dir = sweep_dir / run["run_dir"]
        run_status = json.loads(
            (run_dir / "run_status.json").read_text(encoding="utf-8")
        )
        snapshot = json.loads(
            (run_dir / "config_snapshot.json").read_text(encoding="utf-8")
        )
        planned_cfg = json.loads(
            (
                sweep_dir / "configs" / f"{run['candidate']}_s{run['seed']}.json"
            ).read_text(encoding="utf-8")
        )
        planned_cfg["seed"] = run["seed"]
        mismatched = [
            section
            for section in _COMPARED_SECTIONS
            if planned_cfg.get(section) != snapshot.get(section)
        ]
        if mismatched:
            problems.append(f"{key}: config differs from plan in {mismatched}")
            continue
        values = run_metrics(
            json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
        )
        if not all(math.isfinite(v) for v in values.values()):
            problems.append(f"{key}: non-finite metric")
            continue
        commits.add(run_status["code"]["commit"])
        observed[key] = values
    if len(commits) > 1:
        problems.append(f"runs span several commits: {sorted(commits)}")
    missing = sorted(planned - set(observed))
    unexpected = sorted(set(observed) - planned)
    complete = not problems and not missing and not unexpected

    table = {}
    for candidate in plan["candidates"]:
        name = candidate["name"]
        seeds = [seed for (cand, seed) in sorted(observed) if cand == name]
        metric_names = sorted({m for seed in seeds for m in observed[(name, seed)]})
        table[name] = {
            "description": candidate.get("description", ""),
            "successful_runs": len(seeds),
            "expected_runs": len(candidate.get("seeds", plan["seeds"])),
            "seeds": seeds,
            "metrics": {
                metric: _aggregate([observed[(name, seed)][metric] for seed in seeds])
                for metric in metric_names
            },
            "status": "COMPLETE"
            if len(seeds) == len(candidate.get("seeds", plan["seeds"]))
            else "PARTIAL",
        }
    selected, selection_note = _select(plan, table, complete)
    summary = {
        "sweep_id": plan["sweep_id"],
        "complete_sweep": complete,
        "label": "COMPLETE SWEEP" if complete else "PARTIAL SWEEP",
        "expected_runs": len(planned),
        "successful_runs": len(observed),
        "missing_runs": [list(item) for item in missing],
        "problems": problems,
        "code_commit": sorted(commits),
        "paper_code_sha256": status["code"]["paper_code_sha256"],
        "selected_candidates": selected,
        "selection_note": selection_note,
        "candidates": table,
    }
    if write:
        (sweep_dir / "summary.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
        with (sweep_dir / "summary.csv").open(
            "w", newline="", encoding="utf-8"
        ) as handle:
            writer = csv.writer(handle)
            writer.writerow(
                ["candidate", "metric", "mean", "std", "n", "expected", "status"]
            )
            for name, row in table.items():
                for metric, agg in row["metrics"].items():
                    writer.writerow(
                        [
                            name,
                            metric,
                            agg["mean"],
                            agg["std"],
                            agg["n"],
                            row["expected_runs"],
                            row["status"],
                        ]
                    )
    return summary


def _format_table(summary: dict) -> str:
    lines = [
        f"{summary['label']}: {summary['successful_runs']}/{summary['expected_runs']} runs"
    ]
    for name, row in summary["candidates"].items():
        cells = []
        for metric, agg in row["metrics"].items():
            std = "n/a" if agg["std"] is None else f"{agg['std']:.2f}"
            cells.append(f"{metric}={agg['mean']:.2f}±{std}")
        lines.append(
            f"  {name} [{row['successful_runs']}/{row['expected_runs']}] "
            + "; ".join(cells)
        )
    lines.append(
        f"selected: {summary['selected_candidates']} ({summary['selection_note']})"
    )
    if summary["problems"]:
        lines.append(f"problems: {summary['problems']}")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("sweep_dir", type=Path)
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Recompute without writing and check equality with summary.json",
    )
    args = parser.parse_args()
    summary = summarize(
        args.sweep_dir, write=not args.verify, check_current_code=not args.verify
    )
    print(_format_table(summary))
    if args.verify:
        status = json.loads(
            (args.sweep_dir / "sweep_status.json").read_text(encoding="utf-8")
        )
        recorded = status["code"]["paper_code_sha256"]
        print(
            f"paper code at sweep start {recorded[:12]}; current "
            f"{_paper_code_fingerprint()[:12]} (informational: the numbers are "
            "recomputed from stored artifacts)"
        )
        stored = json.loads(
            (args.sweep_dir / "summary.json").read_text(encoding="utf-8")
        )
        if stored != json.loads(json.dumps(summary)):
            print("VERIFY FAILED: recomputed summary differs from summary.json")
            return 1
        print("VERIFY OK: recomputed summary equals summary.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
