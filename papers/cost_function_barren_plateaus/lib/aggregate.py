"""Read run and sweep artifacts and aggregate them across seeds.

Used by the ``utils/plot_*.py`` figure scripts. Every function reads only
structured artifacts (``run_status.json``, ``metrics.json``,
``iterations.csv``, ``sweep_status.json``) and refuses runs that are not
``COMPLETED``.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np

from .statistics import wilson_interval


def load_completed_run(run_dir: Path) -> dict:
    """Return ``{"run_dir", "status", "metrics", "config"}`` of a completed run.

    Raises
    ------
    ValueError
        If the run did not complete.
    """
    run_dir = Path(run_dir)
    status = json.loads((run_dir / "run_status.json").read_text(encoding="utf-8"))
    if status["status"] != "COMPLETED":
        raise ValueError(f"{run_dir} has status {status['status']}, not COMPLETED")
    return {
        "run_dir": run_dir,
        "status": status,
        "metrics": json.loads(
            (run_dir / status["metrics_path"]).read_text(encoding="utf-8")
        ),
        "config": json.loads(
            (run_dir / status["config_path"]).read_text(encoding="utf-8")
        ),
    }


def read_iterations(run_dir: Path) -> dict[str, np.ndarray]:
    """Columns of ``iterations.csv`` as float arrays (``shot_increased`` as bool)."""
    with (Path(run_dir) / "iterations.csv").open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"{run_dir}/iterations.csv is empty")
    columns = {}
    for key in rows[0]:
        if key == "shot_increased":
            columns[key] = np.array([row[key] == "True" for row in rows])
        else:
            columns[key] = np.array([float(row[key]) for row in rows])
    return columns


def load_sweep(sweep_dir: Path) -> dict:
    """Planned vs observed runs of a sweep, with each completed run loaded.

    Returns
    -------
    dict
        ``spec``, ``status``, ``runs`` (completed and loaded, each with its
        ``candidate`` and ``seed``), ``not_completed`` (run keys) and
        ``expected_runs``.
    """
    sweep_dir = Path(sweep_dir)
    spec = json.loads((sweep_dir / "sweep_spec.json").read_text(encoding="utf-8"))
    status = json.loads((sweep_dir / "sweep_status.json").read_text(encoding="utf-8"))
    runs, not_completed = [], []
    keys = set()
    for entry in status["runs"]:
        key = (json.dumps(entry["candidate"], sort_keys=True), entry["seed"])
        if key in keys:
            raise ValueError(f"Duplicate sweep entry {entry['run_key']}")
        keys.add(key)
        if entry["status"] != "COMPLETED":
            not_completed.append(entry["run_key"])
            continue
        run = load_completed_run(sweep_dir / entry["run_dir"])
        run.update(candidate=entry["candidate"], seed=entry["seed"])
        runs.append(run)
    return {
        "spec": spec,
        "status": status,
        "runs": runs,
        "not_completed": not_completed,
        "expected_runs": status["expected_runs"],
    }


def seed_statistics(values: list[float]) -> dict[str, float]:
    """Mean, sample standard deviation, min, max and count over seeds."""
    array = np.asarray(values, dtype=float)
    if array.size == 0:
        return {
            "mean": math.nan,
            "std": math.nan,
            "min": math.nan,
            "max": math.nan,
            "n": 0,
        }
    return {
        "mean": float(array.mean()),
        "std": float(array.std(ddof=1)) if array.size > 1 else math.nan,
        "min": float(array.min()),
        "max": float(array.max()),
        "n": int(array.size),
    }


def success_summary(final_costs: list[float], threshold: float) -> dict[str, float]:
    """Fraction of runs whose final cost is ``<= threshold``, with a Wilson 95% CI."""
    successes = int(sum(value <= threshold for value in final_costs))
    trials = len(final_costs)
    low, high = wilson_interval(successes, trials)
    return {
        "successes": successes,
        "trials": trials,
        "fraction": successes / trials,
        "ci_low": low,
        "ci_high": high,
    }


def averaged_curve_crossing(
    curves: list[dict[str, np.ndarray]], key: str, threshold: float
) -> dict | None:
    """First iteration where the seed-averaged ``key`` curve is ``<= threshold``.

    Runs that stopped early keep their last value and cumulative shots
    (carry-forward); a run stops early only after reaching the training
    target, so carried values are already below the thresholds used here.
    Returns the iteration and the mean cumulative shots at it, or None.
    """
    length = max(len(curve["iteration"]) for curve in curves)

    def padded(values: np.ndarray) -> np.ndarray:
        return np.concatenate([values, np.full(length - len(values), values[-1])])

    mean_cost = np.mean([padded(curve[key]) for curve in curves], axis=0)
    mean_shots = np.mean(
        [padded(curve["cumulative_shots"]) for curve in curves], axis=0
    )
    crossed = np.nonzero(mean_cost <= threshold)[0]
    if crossed.size == 0:
        return None
    index = int(crossed[0])
    return {"iteration": index + 1, "mean_cumulative_shots": float(mean_shots[index])}
