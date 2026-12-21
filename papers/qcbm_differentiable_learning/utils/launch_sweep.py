#!/usr/bin/env python
"""Coordinator for replicated or swept runs of the QCBM reproduction.

Reads a sweep plan (``configs/sweeps/<name>.json``), runs every candidate x seed through
the shared runtime (``implementation.py``) with a bounded number of parallel workers,
validates each run with the experiment-logging validator, and writes:

* ``sweep.log`` and ``sweep_status.json`` (coordinator only; workers write their own
  ``run.log``);
* ``summary.json``, ``summary.md`` and ``ledger.md``, generated programmatically from the
  structured ``metrics.json`` of every run (never from log text);
* a curated copy of those files in ``results/<sweep_id>/``.

Each planned run gets at most two attempts: the first and one automatic retry after a
failure or an invalid run; the cause is kept in the ledger.

Plan schema (JSON)::

    {"sweep_id": ..., "purpose": ..., "workers": 4, "seeds": [0, 1],
     "candidates": [{"name": ..., "config": "configs/x.json", "flags": ["--depth", "3"],
                     "require_training": true}],
     "reported_metrics": ["final.mmd_to_training"],
     "selection": {"select": true, "metric": "final.mmd_to_validation",
                   "direction": "minimize", "split": "validation",
                   "relative_tie_tolerance": 0.05}}

Usage::

    python utils/launch_sweep.py configs/sweeps/<name>.json --validator <validate_logging.py>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
import re
import shutil
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = PROJECT_DIR.parents[1]
sys.path.insert(0, str(PROJECT_DIR))

from lib.experiment_logging import (  # noqa: E402
    configure_logging,
    git_state,
    sweep_progress,
    utc_now,
    write_json,
)

logger = logging.getLogger("sweep")
MAX_ATTEMPTS = 2
PROGRESS_PATTERN = re.compile(r"TRAIN_STEP_COMPLETED \| step=(\d+)/(\d+)")


def source_digest() -> str:
    """SHA-256 over the code and configs that define a run (the tree may be uncommitted)."""
    digest = hashlib.sha256()
    files = sorted((PROJECT_DIR / "lib").glob("*.py")) + [
        PROJECT_DIR / "cli.json",
        Path(__file__).resolve(),
    ]
    files += sorted((PROJECT_DIR / "configs").glob("*.json"))
    for path in files:
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def metric_at(metrics: dict, dotted_path: str) -> float:
    """Read ``a.b.c`` from a metrics dictionary."""
    value = metrics
    for key in dotted_path.split("."):
        value = value[key]
    return float(value)


class SweepCoordinator:
    """Runs a planned candidate x seed matrix and keeps the sweep evidence current."""

    def __init__(self, plan: dict, validator: Path, workers: int | None) -> None:
        self.plan = plan
        self.validator = validator
        self.workers = workers or plan.get("workers", 1)
        self.sweep_id = plan["sweep_id"]
        self.sweep_dir = PROJECT_DIR / "outdir" / "sweeps" / self.sweep_id
        self.lock = threading.Lock()
        self.code = {**git_state(PROJECT_DIR), "source_digest": source_digest()}
        self.runs: list[dict] = []
        for candidate in plan["candidates"]:
            for repetition, seed in enumerate(plan["seeds"]):
                self.runs.append(
                    {
                        "run_id": f"{candidate['name']}_s{seed}",
                        "candidate": {
                            "name": candidate["name"],
                            "config": candidate["config"],
                            "flags": candidate.get("flags", []),
                        },
                        "seed": seed,
                        "repetition": repetition,
                        "status": "PLANNED",
                        "run_dir": None,
                        "run_log": None,
                        "run_status": None,
                        "config_path": None,
                        "metrics_path": None,
                        "attempts": [],
                        "require_training": candidate.get("require_training", True),
                    }
                )
        self.status = {
            "schema_version": 1,
            "sweep_id": self.sweep_id,
            "status": "RUNNING",
            "started_at": utc_now(),
            "completed_at": None,
            "code": self.code,
            "expected_runs": len(self.runs),
            "runs": self.runs,
            "summary_path": None,
            "selected_candidates": [],
            "error": None,
        }

    def write_status(self) -> None:
        """Rewrite ``sweep_status.json`` and log overall progress (caller holds the lock)."""
        write_json(self.sweep_dir / "sweep_status.json", self.status)
        logger.info("SWEEP_PROGRESS | %s", sweep_progress(self.status))

    def _relative(self, path: Path) -> str:
        return str(path.relative_to(self.sweep_dir))

    def _find_run_dir(self, outdir: Path) -> Path | None:
        found = sorted(outdir.glob("run_*"))
        return found[-1] if found else None

    def _poll_progress(self, entry: dict, outdir: Path) -> None:
        run_dir = self._find_run_dir(outdir)
        if run_dir is None or not (run_dir / "run.log").exists():
            return
        text = (run_dir / "run.log").read_text(encoding="utf-8", errors="replace")
        matches = PROGRESS_PATTERN.findall(text)
        if matches:
            current, total = (int(value) for value in matches[-1])
            with self.lock:
                entry["progress"] = {
                    "current": current,
                    "total": total,
                    "unit": "optimizer steps",
                }
                self.write_status()

    def _validate(self, run_dir: Path, require_training: bool) -> tuple[bool, str]:
        command = [
            sys.executable,
            str(self.validator),
            "--run-dir",
            str(run_dir),
            "--require-evaluation",
        ]
        if require_training:
            command.append("--require-training")
        result = subprocess.run(command, capture_output=True, text=True)
        return result.returncode == 0, (
            result.stdout + result.stderr
        ).strip().splitlines()[-1] if (result.stdout + result.stderr).strip() else ""

    def _attempt(self, entry: dict, attempt: int) -> tuple[bool, str]:
        """Run one attempt of a planned run; returns (success, cause)."""
        candidate = entry["candidate"]
        outdir = self.sweep_dir / "runs" / f"{entry['run_id']}_a{attempt}"
        outdir.mkdir(parents=True, exist_ok=True)
        command = [
            sys.executable,
            str(REPO_ROOT / "implementation.py"),
            "--paper",
            PROJECT_DIR.name,
            "--config",
            candidate["config"],
            "--seed",
            str(entry["seed"]),
            "--outdir",
            str(outdir),
            "--sweep-context",
            json.dumps(
                {
                    "sweep_id": self.sweep_id,
                    "run_id": entry["run_id"],
                    "candidate": candidate,
                    "repetition": entry["repetition"],
                }
            ),
            *candidate["flags"],
        ]
        record = {
            "attempt": attempt,
            "command": " ".join(command),
            "status": "RUNNING",
            "cause": None,
        }
        with self.lock:
            entry["attempts"].append(record)
            entry["status"] = "RUNNING"
            self.write_status()
        environment = dict(
            os.environ,
            OMP_NUM_THREADS="2",
            MKL_NUM_THREADS="2",
            OPENBLAS_NUM_THREADS="2",
        )
        with (self.sweep_dir / "runs" / f"{entry['run_id']}_a{attempt}.out").open(
            "w", encoding="utf-8"
        ) as stdout:
            process = subprocess.Popen(
                command,
                stdout=stdout,
                stderr=subprocess.STDOUT,
                cwd=PROJECT_DIR,
                env=environment,
            )
            while True:
                try:
                    process.wait(timeout=20)
                    break
                except subprocess.TimeoutExpired:
                    self._poll_progress(entry, outdir)
        run_dir = self._find_run_dir(outdir)
        if process.returncode != 0 or run_dir is None:
            return (
                False,
                f"exit code {process.returncode}; see runs/{entry['run_id']}_a{attempt}.out",
            )
        passed, message = self._validate(run_dir, entry["require_training"])
        if not passed:
            return False, f"logging validation failed: {message}"
        metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
        for path in self.plan["reported_metrics"]:
            if not math.isfinite(metric_at(metrics, path)):
                return False, f"non-finite metric {path}"
        with self.lock:
            entry.update(
                run_dir=self._relative(run_dir),
                run_log=self._relative(run_dir / "run.log"),
                run_status=self._relative(run_dir / "run_status.json"),
                config_path=self._relative(run_dir / "config_snapshot.json"),
                metrics_path=self._relative(run_dir / "metrics.json"),
            )
        return True, ""

    def run_planned(self, entry: dict) -> None:
        logger.info(
            "CANDIDATE_STARTED | run_id=%s | seed=%d", entry["run_id"], entry["seed"]
        )
        for attempt in range(1, MAX_ATTEMPTS + 1):
            try:
                success, cause = self._attempt(entry, attempt)
            except Exception as exc:  # coordinator must survive a failing attempt
                logger.exception(
                    "ATTEMPT_ERROR | run_id=%s | attempt=%d", entry["run_id"], attempt
                )
                success, cause = False, f"{type(exc).__name__}: {exc}"
            with self.lock:
                entry["attempts"][-1].update(
                    status="COMPLETED" if success else "FAILED", cause=cause or None
                )
                if success:
                    entry["status"] = "COMPLETED"
                    entry["progress"] = {"current": 1, "total": 1, "unit": "run"}
                elif attempt == MAX_ATTEMPTS:
                    entry["status"] = "FAILED"
                else:
                    entry["status"] = "PLANNED"
                self.write_status()
            if success:
                logger.info(
                    "CANDIDATE_COMPLETED | run_id=%s | metrics=%s",
                    entry["run_id"],
                    entry["metrics_path"],
                )
                return
            if attempt < MAX_ATTEMPTS:
                logger.warning(
                    "ATTEMPT_RETRY | run_id=%s | cause=%s", entry["run_id"], cause
                )
        logger.error("CANDIDATE_FAILED | run_id=%s | cause=%s", entry["run_id"], cause)

    def summarize(self) -> dict:
        """Aggregate per-candidate statistics from structured metrics and apply the selection rule."""
        selection = self.plan.get("selection", {"select": False})
        rows = []
        for candidate in self.plan["candidates"]:
            entries = [
                run
                for run in self.runs
                if run["candidate"]["name"] == candidate["name"]
            ]
            completed = [run for run in entries if run["status"] == "COMPLETED"]
            values = {path: [] for path in self.plan["reported_metrics"]}
            for run in completed:
                metrics = json.loads(
                    (self.sweep_dir / run["metrics_path"]).read_text(encoding="utf-8")
                )
                for path in values:
                    values[path].append(metric_at(metrics, path))
            statistics = {}
            for path, series in values.items():
                count = len(series)
                mean = sum(series) / count if count else float("nan")
                std = (
                    (sum((value - mean) ** 2 for value in series) / (count - 1)) ** 0.5
                    if count > 1
                    else float("nan")
                )
                statistics[path] = {
                    "mean": mean,
                    "std": std,
                    "min": min(series) if series else None,
                    "max": max(series) if series else None,
                    "per_seed": series,
                }
            rows.append(
                {
                    "candidate": candidate["name"],
                    "successful_runs": len(completed),
                    "expected_runs": len(entries),
                    "status": "COMPLETE"
                    if len(completed) == len(entries)
                    else "PARTIAL",
                    "metrics": statistics,
                }
            )
        complete = all(row["status"] == "COMPLETE" for row in rows)
        selected: list[str] = []
        if selection.get("select"):
            eligible = [row for row in rows if row["status"] == "COMPLETE"]
            if eligible:
                sign = 1.0 if selection["direction"] == "minimize" else -1.0
                best = min(
                    sign * row["metrics"][selection["metric"]]["mean"]
                    for row in eligible
                )
                tolerance = selection["relative_tie_tolerance"] * abs(best)
                selected = [
                    row["candidate"]
                    for row in eligible
                    if sign * row["metrics"][selection["metric"]]["mean"]
                    <= best + tolerance
                ]
        return {
            "sweep_id": self.sweep_id,
            "purpose": self.plan.get("purpose"),
            "coverage": "COMPLETE SWEEP" if complete else "PARTIAL SWEEP",
            "planned_runs": len(self.runs),
            "completed_runs": sum(run["status"] == "COMPLETED" for run in self.runs),
            "seeds": self.plan["seeds"],
            "selection_rule": selection,
            "selected_candidates": selected,
            "selection_note": (
                "Tied within the declared tolerance; no single winner is declared."
                if len(selected) > 1
                else (
                    "A partial sweep has no unqualified selected candidate."
                    if selected and not complete
                    else ""
                )
            ),
            "code": self.code,
            "candidates": rows,
        }

    def write_reports(self, summary: dict) -> None:
        write_json(self.sweep_dir / "summary.json", summary)
        metric_paths = self.plan["reported_metrics"]
        lines = [
            f"# {self.sweep_id}",
            "",
            f"{summary['coverage']}: {summary['completed_runs']} of {summary['planned_runs']} runs completed (seeds {summary['seeds']}).",
            "",
        ]
        lines.append(
            "| Candidate | Successful / expected | "
            + " | ".join(f"{path} (mean ± std)" for path in metric_paths)
            + " | Status |"
        )
        lines.append("|---|---:|" + "---:|" * len(metric_paths) + "---|")
        for row in summary["candidates"]:
            cells = [
                f"{row['metrics'][path]['mean']:.4g} ± {row['metrics'][path]['std']:.2g}"
                for path in metric_paths
            ]
            lines.append(
                f"| {row['candidate']} | {row['successful_runs']} / {row['expected_runs']} | "
                + " | ".join(cells)
                + f" | {row['status']} |"
            )
        if summary["selection_rule"].get("select"):
            lines += [
                "",
                f"Selection rule: {summary['selection_rule']}",
                f"Selected: {summary['selected_candidates']} {summary['selection_note']}",
            ]
        (self.sweep_dir / "summary.md").write_text(
            "\n".join(lines) + "\n", encoding="utf-8"
        )

        ledger = [
            "| Candidate | Seed | Attempt | Status | Exact command | Run log | Run status | Config snapshot | Metric artifact | Code commit | Notes |",
            "|---|---|---:|---|---|---|---|---|---|---|---|",
        ]
        for run in self.runs:
            for attempt in run["attempts"]:
                ok = attempt["status"] == "COMPLETED"
                ledger.append(
                    f"| {run['candidate']['name']} | {run['seed']} | {attempt['attempt']} | {attempt['status']} | `{attempt['command']}` | "
                    f"{run['run_log'] if ok else ''} | {run['run_status'] if ok else ''} | {run['config_path'] if ok else ''} | {run['metrics_path'] if ok else ''} | {self.code['commit'][:10]} | {attempt['cause'] or ''} |"
                )
        (self.sweep_dir / "ledger.md").write_text(
            "\n".join(ledger) + "\n", encoding="utf-8"
        )

        curated = PROJECT_DIR / "results" / self.sweep_id
        curated.mkdir(parents=True, exist_ok=True)
        for name in (
            "sweep_status.json",
            "summary.json",
            "summary.md",
            "ledger.md",
            "sweep.log",
        ):
            shutil.copy2(self.sweep_dir / name, curated / name)

    def run(self) -> int:
        if (self.sweep_dir / "sweep_status.json").exists():
            raise SystemExit(
                f"Sweep directory already exists: {self.sweep_dir}; choose a new sweep_id"
            )
        self.sweep_dir.mkdir(parents=True)
        write_json(self.sweep_dir / "sweep_plan.json", self.plan)
        configure_logging(self.sweep_dir / "sweep.log", console=True)
        logger.info(
            "SWEEP_STARTED | sweep_id=%s | expected_runs=%d | workers=%d | commit=%s | dirty=%s",
            self.sweep_id,
            len(self.runs),
            self.workers,
            self.code["commit"][:10],
            self.code["dirty"],
        )
        with self.lock:
            self.write_status()
        try:
            with ThreadPoolExecutor(max_workers=self.workers) as pool:
                list(pool.map(self.run_planned, self.runs))
            summary = self.summarize()
            completed = summary["completed_runs"]
            terminal = (
                "COMPLETED"
                if completed == len(self.runs)
                else ("PARTIAL" if completed else "FAILED")
            )
            self.status.update(
                status=terminal,
                completed_at=utc_now(),
                summary_path="summary.json",
                selected_candidates=summary["selected_candidates"],
            )
            write_json(self.sweep_dir / "sweep_status.json", self.status)
            logger.info(
                "SWEEP_%s | summary=%s | selected=%s",
                terminal,
                "summary.json",
                summary["selected_candidates"],
            )
            self.write_reports(summary)
            return 0 if terminal == "COMPLETED" else 1
        except Exception as exc:
            self.status.update(
                status="FAILED",
                completed_at=utc_now(),
                error={"type": type(exc).__name__, "message": str(exc)},
            )
            write_json(self.sweep_dir / "sweep_status.json", self.status)
            logger.exception("SWEEP_FAILED | sweep_id=%s", self.sweep_id)
            raise


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("plan", type=Path, help="Sweep plan JSON")
    parser.add_argument(
        "--validator",
        type=Path,
        required=True,
        help="Path to validate_logging.py of the experiment-logging skill",
    )
    parser.add_argument(
        "--workers", type=int, default=None, help="Override the plan's worker count"
    )
    args = parser.parse_args(argv)
    plan_path = args.plan if args.plan.is_absolute() else PROJECT_DIR / args.plan
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    return SweepCoordinator(plan, args.validator, args.workers).run()


if __name__ == "__main__":
    raise SystemExit(main())
