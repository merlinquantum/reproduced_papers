"""Aggregate a finished sweep from its structured run artifacts.

Usage::

    python papers/multiphoton_qml_scaling/utils/summarize_sweep.py <sweep_dir>

Reads ``sweep_plan.json``, ``sweep_status.json`` and every completed run's
``metrics.json`` (and ``curves.npz`` for metric learning), checks coverage against
the plan, rejects duplicate or non-finite included results, and writes
``summary.json``, ``summary.csv`` and ``summary_curves.npz`` in the sweep directory.
Values are aggregated at full precision; nothing is parsed from logs.

Per candidate it reports the run counts and, for

* unitary learning: success rate (final Eq. 8 closeness below the task threshold),
  success rate of the best iterate, mean / median / std of the final Eq. 8 and
  identity-permutation closeness, and second-round outcomes when present;
* metric learning: mean, std, 95 % CI and median of the test loss at the epoch-300
  horizon (curves padded with their last value, as the authors' ``tolerant_mean``),
  of the final test loss, final test pairwise accuracy and 1-NN accuracy.
"""

from __future__ import annotations

import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

HORIZON = 300


def describe(values: list[float]) -> dict[str, float]:
    """Mean, sample std, 95 % t-interval of the mean, median, min and max."""
    array = np.asarray(values, dtype=np.float64)
    count = array.size
    mean = float(array.mean())
    std = float(array.std(ddof=1)) if count > 1 else float("nan")
    half_width = (
        float(stats.t.ppf(0.975, count - 1) * std / math.sqrt(count))
        if count > 1
        else float("nan")
    )
    return {
        "mean": mean,
        "std": std,
        "ci95_low": mean - half_width,
        "ci95_high": mean + half_width,
        "median": float(np.median(array)),
        "min": float(array.min()),
        "max": float(array.max()),
    }


def padded(curve: np.ndarray, horizon: int) -> np.ndarray:
    """First ``horizon`` entries, padded with the last value (authors' convention)."""
    if curve.size >= horizon:
        return curve[:horizon]
    return np.concatenate([curve, np.repeat(curve[-1], horizon - curve.size)])


def wilson_interval(successes: int, trials: int) -> list[float]:
    """Wilson score 95 % interval for a binomial proportion."""
    z = 1.959963984540054
    p = successes / trials
    centre = (p + z**2 / (2 * trials)) / (1 + z**2 / trials)
    half = (
        z
        * math.sqrt(p * (1 - p) / trials + z**2 / (4 * trials**2))
        / (1 + z**2 / trials)
    )
    return [centre - half, centre + half]


def summarize_unitary(records: list[dict]) -> dict:
    threshold = records[0]["metrics"]["success_threshold"]
    final_eq8 = [r["metrics"]["final"]["closeness_eq8"] for r in records]
    best_eq8 = [r["metrics"]["best"]["closeness_eq8"] for r in records]
    final_identity = [
        r["metrics"]["final"]["closeness_identity_permutation"] for r in records
    ]
    successes = sum(v < threshold for v in final_eq8)
    summary = {
        "success_threshold": threshold,
        "successes_final": int(successes),
        "success_rate_final": successes / len(final_eq8),
        "success_rate_final_wilson95": wilson_interval(successes, len(final_eq8)),
        "success_rate_best": float(np.mean([v < threshold for v in best_eq8])),
        "final_closeness_eq8": describe(final_eq8),
        "best_closeness_eq8": describe(best_eq8),
        "final_closeness_identity_permutation": describe(final_identity),
    }
    second = [r["metrics"].get("second_round") for r in records]
    if all(s is not None for s in second):
        found = [bool(s["permutation_found"]) for s in second]
        full = [s["closeness_full"] for s in second if s["closeness_full"] is not None]
        summary["second_round"] = {
            "permutation_found_rate": float(np.mean(found)),
            "closeness_full": describe(full) if full else None,
            # Runs whose permutation was not recovered have no full closeness and
            # count as failures of the full-unitary task.
            "success_rate_full": sum(c < threshold for c in full) / len(second),
        }
    return summary


def summarize_metric(records: list[dict]) -> tuple[dict, dict[str, np.ndarray]]:
    horizon_loss, curves_loss, curves_accuracy = [], [], []
    for record in records:
        curve = np.load(record["run_dir"] / "curves.npz")
        loss = padded(np.asarray(curve["test_loss"], dtype=np.float64), HORIZON)
        accuracy = padded(
            np.asarray(curve["test_pair_accuracy"], dtype=np.float64), HORIZON
        )
        curves_loss.append(loss)
        curves_accuracy.append(accuracy)
        horizon_loss.append(float(loss[-1]))
    finals = [r["metrics"]["final"] for r in records]
    summary = {
        "trainable_parameters": sorted(
            {r["metrics"]["trainable_parameters"] for r in records}
        ),
        "embedding_dimension": sorted(
            {r["metrics"]["embedding_dimension"] for r in records}
        ),
        "test_loss_at_horizon": describe(horizon_loss),
        "final_test_loss": describe([f["test_loss"] for f in finals]),
        "final_test_pair_accuracy": describe([f["test_pair_accuracy"] for f in finals]),
        "final_test_nn_accuracy": describe([f["test_nn_accuracy"] for f in finals]),
        "final_train_loss": describe([f["train_loss"] for f in finals]),
        "epochs_completed": [
            min(f["epochs_completed"] for f in finals),
            max(f["epochs_completed"] for f in finals),
        ],
        "stop_reasons": dict(
            zip(*np.unique([f["stop_reason"] for f in finals], return_counts=True))
        ),
    }
    summary["stop_reasons"] = {
        str(k): int(v) for k, v in summary["stop_reasons"].items()
    }
    stacked_loss = np.stack(curves_loss)
    stacked_accuracy = np.stack(curves_accuracy)
    curves = {
        "test_loss_mean": stacked_loss.mean(axis=0),
        "test_loss_std": stacked_loss.std(axis=0),
        "test_pair_accuracy_mean": stacked_accuracy.mean(axis=0),
        "test_pair_accuracy_std": stacked_accuracy.std(axis=0),
    }
    return summary, curves


def finite(value) -> bool:
    if isinstance(value, dict):
        return all(finite(v) for v in value.values())
    if isinstance(value, list):
        return all(finite(v) for v in value)
    if isinstance(value, float):
        return math.isfinite(value)
    return True


def main(sweep_dir: Path) -> None:
    plan = json.loads((sweep_dir / "sweep_plan.json").read_text())
    status = json.loads((sweep_dir / "sweep_status.json").read_text())
    planned = {
        (json.dumps(r["candidate"], sort_keys=True), r["repetition"])
        for r in plan["planned_runs"]
    }
    groups: dict[str, list[dict]] = defaultdict(list)
    seen: set[tuple[str, str]] = set()
    rejected, missing = [], []
    for entry in status["runs"]:
        key = (json.dumps(entry["candidate"], sort_keys=True), entry["repetition"])
        if entry["status"] != "COMPLETED":
            missing.append({"run_id": entry["run_id"], "status": entry["status"]})
            continue
        if key in seen:
            raise ValueError(f"duplicate included result {key}")
        seen.add(key)
        run_dir = (sweep_dir / entry["run_dir"]).resolve()
        run_status = json.loads((run_dir / "run_status.json").read_text())
        metrics = json.loads((run_dir / "metrics.json").read_text())
        if run_status["sweep_id"] != status["sweep_id"] or not finite(metrics):
            rejected.append(
                {"run_id": entry["run_id"], "reason": "stale or non-finite"}
            )
            continue
        groups[key[0]].append({"metrics": metrics, "run_dir": run_dir, "entry": entry})
    expected_per_candidate = defaultdict(int)
    for candidate, _ in planned:
        expected_per_candidate[candidate] += 1

    rows, curves_out = [], {}
    for candidate in sorted(expected_per_candidate):
        records = groups.get(candidate, [])
        row = {
            "candidate": json.loads(candidate),
            "successful_runs": len(records),
            "expected_runs": expected_per_candidate[candidate],
            "status": "COMPLETE"
            if len(records) == expected_per_candidate[candidate]
            else "PARTIAL",
        }
        if records:
            experiment = records[0]["metrics"]["experiment"]
            if experiment == "unitary_learning":
                row["aggregate"] = summarize_unitary(records)
            elif experiment == "metric_learning":
                row["aggregate"], curves = summarize_metric(records)
                tag = "|".join(f"{k}={v}" for k, v in json.loads(candidate).items())
                for name, value in curves.items():
                    curves_out[f"{tag}::{name}"] = value
            else:
                raise ValueError(f"no summary rule for experiment {experiment!r}")
        rows.append(row)

    complete = not missing and not rejected and seen == planned
    summary = {
        "sweep_id": status["sweep_id"],
        "coverage": "COMPLETE SWEEP" if complete else "PARTIAL SWEEP",
        "planned_runs": len(planned),
        "included_runs": len(seen) - len(rejected),
        "missing_or_failed": missing,
        "rejected": rejected,
        "selection": plan["spec"]["selection"],
        "horizon_epochs": HORIZON,
        "candidates": rows,
        "command": f"python papers/multiphoton_qml_scaling/utils/summarize_sweep.py {sweep_dir}",
    }
    (sweep_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    if curves_out:
        np.savez(sweep_dir / "summary_curves.npz", **curves_out)
    with open(sweep_dir / "summary.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["candidate", "successful_runs", "expected_runs", "status", "aggregate"]
        )
        for row in rows:
            writer.writerow(
                [
                    json.dumps(row["candidate"]),
                    row["successful_runs"],
                    row["expected_runs"],
                    row["status"],
                    json.dumps(row.get("aggregate")),
                ]
            )
    print(
        f"{summary['coverage']}: {summary['included_runs']}/{summary['planned_runs']} runs"
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
