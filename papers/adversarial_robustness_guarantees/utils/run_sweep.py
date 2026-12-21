"""Sweep coordinator: run a planned set of experiment runs and record the sweep.

A sweep spec (JSON, under ``configs/sweeps/``) lists every planned run::

    {
      "sweep_id": "e7_loe_hea",
      "purpose": "...",
      "workers": 2,
      "selection": {"rule": "none"},
      "runs": [
        {"label": "n6", "config": "configs/e7_loe_original.json",
         "overrides": {"n_qubits": 6}, "seed": 42, "repetition": 0,
         "candidate": {"n_qubits": 6}, "cli": ["--dtype", "float64"]}
      ]
    }

Each run is executed as its own ``implementation.py`` process with a merged
config written to ``<sweep_dir>/configs/<label>.json`` and its own output
directory ``<sweep_dir>/<label>/run_*``, so parallel workers never share a log
handler or collide on the timestamped run name. The coordinator alone writes
``sweep.log``, ``sweep_status.json`` and ``summary.json``; the summary is built
from each run's ``metrics.json`` only.

Selection rules
---------------
``{"rule": "none"}``
    No candidate is selected (physics scans over n or depth).
``{"rule": "max_mean", "metric": [...], "reduce": r, "group_by": [...], "tie_tolerance": t}``
    For predeclared hyperparameter grids: group runs by the candidate keys in
    ``group_by``, reduce the value at the ``metric`` key path of
    ``metrics.json`` to a scalar (see :func:`metric_at`), average it over each
    group's runs and pick the largest mean; every candidate within
    ``tie_tolerance`` of it is reported as tied.

Usage
-----
    python utils/run_sweep.py configs/sweeps/<spec>.json
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import math
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

PAPER_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = PAPER_DIR.parents[1]
PAPER_NAME = PAPER_DIR.name
sys.path[:0] = [str(REPO_ROOT), str(PAPER_DIR.parent)]

from adversarial_robustness_guarantees.lib.experiment_logging import (  # noqa: E402
    configure_logging,
    git_state,
    sweep_progress,
    utc_now,
    write_json,
)

logger = logging.getLogger("sweep")

REQUIRED_RUN_KEYS = ("label", "config", "overrides", "seed", "repetition", "candidate")


def deep_update(base: dict, updates: dict) -> dict:
    """Recursively merge ``updates`` into ``base`` and return ``base``."""
    for key, value in updates.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            deep_update(base[key], value)
        else:
            base[key] = value
    return base


def load_spec(path: Path) -> dict[str, Any]:
    """Load and validate a sweep spec.

    Raises
    ------
    ValueError
        If a required key is missing or labels repeat.
    """
    spec = json.loads(path.read_text(encoding="utf-8"))
    for key in ("sweep_id", "purpose", "workers", "selection", "runs"):
        if key not in spec:
            raise ValueError(f"Sweep spec {path} is missing '{key}'")
    labels = []
    for run in spec["runs"]:
        missing = [key for key in REQUIRED_RUN_KEYS if key not in run]
        if missing:
            raise ValueError(f"Run {run.get('label')} is missing {missing}")
        labels.append(run["label"])
    if len(labels) != len(set(labels)):
        raise ValueError("Run labels must be unique within a sweep")
    return spec


def metric_at(metrics: dict, key_path: list[str | int], reduce: str) -> float:
    """Scalar selection value at ``key_path`` in a metrics mapping.

    ``reduce`` is ``"scalar"`` when the path ends on a number, or
    ``"mean_over_list"`` when it ends on a per-depth list (e.g.
    ``["success", "mean"]`` of E9, averaged over all depths).
    """
    value: Any = metrics
    for key in key_path:
        value = value[key]
    if reduce == "scalar":
        return float(value)
    if reduce == "mean_over_list":
        return float(sum(value) / len(value))
    raise ValueError(f"Unknown reduce '{reduce}'")


def select_candidates(selection: dict, entries: list[dict]) -> tuple[list, list]:
    """Apply the predeclared selection rule to completed runs.

    Returns
    -------
    tuple
        ``(table, selected)``: one row per candidate group and the selected
        (or tied) candidate groups.
    """
    if selection["rule"] == "none":
        return [], []
    if selection["rule"] != "max_mean":
        raise ValueError(f"Unknown selection rule '{selection['rule']}'")
    groups: dict[str, dict[str, Any]] = {}
    for entry in entries:
        group = {key: entry["candidate"][key] for key in selection["group_by"]}
        key = json.dumps(group, sort_keys=True)
        row = groups.setdefault(key, {"candidate": group, "values": [], "expected": 0})
        row["expected"] += 1
        if entry["status"] == "COMPLETED":
            row["values"].append(
                metric_at(entry["metrics"], selection["metric"], selection["reduce"])
            )
    table = []
    for row in groups.values():
        values = row["values"]
        finite = [value for value in values if math.isfinite(value)]
        mean = sum(finite) / len(finite) if finite else None
        spread = (
            math.sqrt(sum((v - mean) ** 2 for v in finite) / (len(finite) - 1))
            if len(finite) > 1
            else None
        )
        table.append(
            {
                "candidate": row["candidate"],
                "successful_runs": len(finite),
                "expected_runs": row["expected"],
                "mean": mean,
                "std": spread,
                "complete": len(finite) == row["expected"],
            }
        )
    eligible = [row for row in table if row["complete"]]
    if len(eligible) != len(table) or not eligible:
        return table, []
    best = max(row["mean"] for row in eligible)
    tolerance = float(selection["tie_tolerance"])
    selected = [row["candidate"] for row in eligible if best - row["mean"] <= tolerance]
    return table, selected


class SweepCoordinator:
    """Run the planned runs of one sweep and keep its status file current."""

    def __init__(self, spec: dict[str, Any], spec_path: Path) -> None:
        self.spec = spec
        stamp = time.strftime("%Y%m%d-%H%M%S")
        self.sweep_dir = PAPER_DIR / "outdir" / "sweeps" / f"{spec['sweep_id']}_{stamp}"
        self.sweep_dir.mkdir(parents=True, exist_ok=False)
        (self.sweep_dir / "configs").mkdir()
        (self.sweep_dir / "sweep_spec.json").write_text(
            spec_path.read_text(encoding="utf-8"), encoding="utf-8"
        )
        self.lock = threading.Lock()
        self.status: dict[str, Any] = {
            "schema_version": 1,
            "sweep_id": spec["sweep_id"],
            "status": "RUNNING",
            "started_at": utc_now(),
            "completed_at": None,
            "code": git_state(REPO_ROOT),
            "expected_runs": len(spec["runs"]),
            "runs": [self._planned_entry(run) for run in spec["runs"]],
            "summary_path": None,
            "selected_candidates": [],
            "error": None,
        }

    @staticmethod
    def _planned_entry(run: dict) -> dict[str, Any]:
        return {
            "run_id": None,
            "candidate": run["candidate"],
            "seed": run["seed"],
            "repetition": run["repetition"],
            "status": "PLANNED",
            "run_dir": None,
            "run_log": None,
            "run_status": None,
            "config_path": None,
            "metrics_path": None,
            "label": run["label"],
        }

    def _write_status(self) -> None:
        write_json(self.sweep_dir / "sweep_status.json", self.status)
        if self.status["status"] == "RUNNING":
            logger.info("SWEEP_PROGRESS | %s", sweep_progress(self.status))

    def _merged_config(self, run: dict) -> Path:
        base = json.loads((PAPER_DIR / run["config"]).read_text(encoding="utf-8"))
        cfg = deep_update(copy.deepcopy(base), run["overrides"])
        cfg["sweep_id"] = self.spec["sweep_id"]
        cfg["candidate"] = run["candidate"]
        cfg["repetition"] = run["repetition"]
        path = self.sweep_dir / "configs" / f"{run['label']}.json"
        path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        return path

    def _execute(self, index: int) -> None:
        run = self.spec["runs"][index]
        entry = self.status["runs"][index]
        config_path = self._merged_config(run)
        run_parent = self.sweep_dir / run["label"]
        command = [
            sys.executable,
            str(REPO_ROOT / "implementation.py"),
            "--paper",
            PAPER_NAME,
            "--config",
            str(config_path),
            "--outdir",
            str(run_parent),
            "--seed",
            str(run["seed"]),
            *run.get("cli", []),
        ]
        with self.lock:
            entry["status"] = "RUNNING"
            entry["command"] = " ".join(command)
            logger.info(
                "CANDIDATE_STARTED | run_id=%s | candidate=%s",
                run["label"],
                json.dumps(run["candidate"], sort_keys=True),
            )
            self._write_status()
        run_parent.mkdir(parents=True, exist_ok=True)
        with open(run_parent / "console.txt", "w", encoding="utf-8") as console:
            return_code = subprocess.call(
                command, cwd=REPO_ROOT, stdout=console, stderr=subprocess.STDOUT
            )
        run_dirs = sorted(run_parent.glob("run_*"))
        with self.lock:
            if run_dirs:
                run_dir = run_dirs[-1]
                relative = run_dir.relative_to(self.sweep_dir)
                entry.update(
                    run_id=run_dir.name,
                    run_dir=str(relative),
                    run_log=str(relative / "run.log"),
                    run_status=str(relative / "run_status.json"),
                    config_path=str(relative / "config_snapshot.json"),
                    metrics_path=str(relative / "metrics.json"),
                )
            run_state = self._run_state(run_dirs[-1] if run_dirs else None)
            if return_code == 0 and run_state == "COMPLETED":
                entry["status"] = "COMPLETED"
                logger.info(
                    "CANDIDATE_COMPLETED | run_id=%s | metrics=%s",
                    entry["run_id"],
                    entry["metrics_path"],
                )
            else:
                entry["status"] = "FAILED"
                entry["error"] = f"exit code {return_code}, run status {run_state}"
                logger.error(
                    "CANDIDATE_FAILED | run_id=%s | label=%s | %s",
                    entry["run_id"],
                    run["label"],
                    entry["error"],
                )
            self._write_status()

    @staticmethod
    def _run_state(run_dir: Path | None) -> str:
        if run_dir is None:
            return "MISSING"
        status_path = run_dir / "run_status.json"
        if not status_path.is_file() or not (run_dir / "metrics.json").is_file():
            return "MISSING_ARTIFACTS"
        return json.loads(status_path.read_text(encoding="utf-8"))["status"]

    def _write_summary(self) -> Path:
        entries = []
        for run, entry in zip(self.spec["runs"], self.status["runs"], strict=True):
            record = {
                "label": run["label"],
                "candidate": run["candidate"],
                "seed": run["seed"],
                "repetition": run["repetition"],
                "status": entry["status"],
                "run_dir": entry["run_dir"],
                "metrics": None,
            }
            if entry["status"] == "COMPLETED":
                record["metrics"] = json.loads(
                    (self.sweep_dir / entry["metrics_path"]).read_text(encoding="utf-8")
                )
            entries.append(record)
        table, selected = select_candidates(self.spec["selection"], entries)
        completed = sum(entry["status"] == "COMPLETED" for entry in entries)
        summary = {
            "sweep_id": self.spec["sweep_id"],
            "purpose": self.spec["purpose"],
            "selection": self.spec["selection"],
            "expected_runs": len(entries),
            "completed_runs": completed,
            "coverage_complete": completed == len(entries),
            "candidate_table": table,
            "selected_candidates": selected,
            "runs": entries,
        }
        path = self.sweep_dir / "summary.json"
        write_json(path, summary)
        self.status["selected_candidates"] = selected
        return path

    def run(self) -> int:
        """Execute every planned run and finalise the sweep records."""
        configure_logging(self.sweep_dir / "sweep.log")
        logger.info(
            "SWEEP_STARTED | sweep_id=%s | expected_runs=%d",
            self.spec["sweep_id"],
            len(self.spec["runs"]),
        )
        self._write_status()
        try:
            with ThreadPoolExecutor(max_workers=int(self.spec["workers"])) as pool:
                list(pool.map(self._execute, range(len(self.spec["runs"]))))
            summary_path = self._write_summary()
        except Exception as error:
            self.status.update(
                status="FAILED",
                completed_at=utc_now(),
                error={"type": type(error).__name__, "message": str(error)},
            )
            write_json(self.sweep_dir / "sweep_status.json", self.status)
            logger.exception("SWEEP_FAILED | sweep_id=%s", self.spec["sweep_id"])
            raise
        completed = sum(run["status"] == "COMPLETED" for run in self.status["runs"])
        self.status["summary_path"] = summary_path.name
        self.status["completed_at"] = utc_now()
        if completed == len(self.status["runs"]):
            self.status["status"] = "COMPLETED"
            write_json(self.sweep_dir / "sweep_status.json", self.status)
            logger.info(
                "SWEEP_COMPLETED | summary=%s | selected=%s",
                summary_path.name,
                json.dumps(self.status["selected_candidates"]),
            )
            return 0
        if completed == 0:
            self.status["status"] = "FAILED"
            self.status["error"] = {
                "type": "AllRunsFailed",
                "message": "no planned run completed",
            }
            write_json(self.sweep_dir / "sweep_status.json", self.status)
            try:
                raise RuntimeError("no planned run completed")
            except RuntimeError:
                logger.exception("SWEEP_FAILED | sweep_id=%s", self.spec["sweep_id"])
            return 1
        self.status["status"] = "PARTIAL"
        write_json(self.sweep_dir / "sweep_status.json", self.status)
        logger.warning(
            "SWEEP_PARTIAL | summary=%s | completed=%d/%d",
            summary_path.name,
            completed,
            len(self.status["runs"]),
        )
        return 2


def main() -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("spec", type=Path, help="Sweep spec JSON")
    args = parser.parse_args()
    spec_path = args.spec if args.spec.is_absolute() else PAPER_DIR / args.spec
    coordinator = SweepCoordinator(load_spec(spec_path), spec_path)
    print(coordinator.sweep_dir / "sweep_status.json", flush=True)
    return coordinator.run()


if __name__ == "__main__":
    sys.exit(main())
