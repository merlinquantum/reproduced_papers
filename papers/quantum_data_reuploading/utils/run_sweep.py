"""Sweep coordinator: one run per (candidate, seed), with a validated ledger.

A sweep plan (``configs/sweeps/<name>.json``) lists candidates and seeds. The
coordinator launches ``implementation.py`` once per planned run, each in its own
output directory, and alone writes ``sweep.log``, ``sweep_status.json`` and
``summary.json`` under ``<outdir>/sweep_<name>_<timestamp>/`` following the
``experiment-logging`` contract. Workers write only their own ``run.log``.

The sweeps of this reproduction are descriptive (accuracy as a function of the
number of layers), so no candidate is selected; ``selected_candidates`` is empty.

Plan format
-----------
``name``
    Short sweep name.
``description``
    One sentence on purpose.
``candidates``
    List of ``{"label", "config", "args"}``: a config path relative to the paper
    directory and extra command-line flags for ``implementation.py``.
``seeds``
    Seeds, one run per seed and candidate; the position is the repetition index.
``paper_test_accuracy``
    Optional ``{label: value}`` of the paper's single-run values, for display only.

Usage
-----
``python utils/run_sweep.py --plan configs/sweeps/purity_depth.json --outdir
outdir --workers 1``
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import statistics
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = PROJECT_DIR.parents[1]
for _path in (REPO_ROOT, PROJECT_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from lib.experiment_logging import (  # noqa: E402
    configure_logging,
    git_state,
    sweep_progress,
    utc_now,
    write_json,
)

logger = logging.getLogger("sweep")

SCHEMA_VERSION = 1
POLL_SECONDS = 3.0
PAPER_NAME = "quantum_data_reuploading"
# Keys that legitimately differ between runs of one candidate.
_PER_RUN_CONFIG_KEYS = ("seed", "outdir")
_PER_RUN_EXPERIMENT_KEYS = ("repetition", "sweep_id")


def load_plan(path: Path) -> dict:
    """Load and validate a sweep plan.

    Parameters
    ----------
    path : pathlib.Path
        Plan JSON file.

    Returns
    -------
    dict
        The plan.

    Raises
    ------
    KeyError
        If a required plan key is missing.
    ValueError
        If labels are not unique or a list is empty.
    """
    plan = json.loads(path.read_text(encoding="utf-8"))
    missing = [
        key for key in ("name", "description", "candidates", "seeds") if key not in plan
    ]
    if missing:
        raise KeyError(f"Sweep plan {path} is missing keys: {missing}")
    labels = [candidate["label"] for candidate in plan["candidates"]]
    if not labels or len(set(labels)) != len(labels):
        raise ValueError("Candidate labels must be non-empty and unique.")
    if not plan["seeds"] or len(set(plan["seeds"])) != len(plan["seeds"]):
        raise ValueError("Seeds must be non-empty and unique.")
    for candidate in plan["candidates"]:
        for key in ("label", "config", "args"):
            if key not in candidate:
                raise KeyError(f"Candidate {candidate} is missing '{key}'.")
    return plan


class SweepCoordinator:
    """Launch the planned runs and keep the sweep ledger current.

    Parameters
    ----------
    plan : dict
        Validated sweep plan.
    sweep_dir : pathlib.Path
        Directory that receives the sweep artifacts and the run directories.
    workers : int
        Number of runs executed concurrently.
    """

    def __init__(self, plan: dict, sweep_dir: Path, workers: int):
        self.plan = plan
        self.sweep_dir = sweep_dir
        self.workers = workers
        self.lock = threading.Lock()
        self.sweep_id = sweep_dir.name
        self.status: dict = {
            "schema_version": SCHEMA_VERSION,
            "sweep_id": self.sweep_id,
            "status": "RUNNING",
            "started_at": utc_now(),
            "completed_at": None,
            "code": git_state(REPO_ROOT),
            "expected_runs": len(plan["candidates"]) * len(plan["seeds"]),
            "runs": [],
            "summary_path": None,
            "selected_candidates": [],
            "error": None,
        }
        self._last_progress_text = ""

    # -- ledger ---------------------------------------------------------
    def _write_status(self) -> None:
        write_json(self.sweep_dir / "sweep_status.json", self.status)
        if self.status["status"] == "RUNNING":
            text = sweep_progress(self.status)
            if text != self._last_progress_text:
                self._last_progress_text = text
                logger.info("SWEEP_PROGRESS | %s", text)

    def _planned_entries(self) -> list[dict]:
        entries = []
        for candidate in self.plan["candidates"]:
            for repetition, seed in enumerate(self.plan["seeds"]):
                entries.append(
                    {
                        "run_id": None,
                        "label": candidate["label"],
                        "candidate": {"label": candidate["label"]},
                        "seed": seed,
                        "repetition": repetition,
                        "status": "PLANNED",
                        "attempt": 0,
                        "run_dir": None,
                        "run_log": None,
                        "run_status": None,
                        "config_path": None,
                        "metrics_path": None,
                        "command": None,
                        "returncode": None,
                    }
                )
        return entries

    def _relative(self, path: Path) -> str:
        return os.path.relpath(path, self.sweep_dir)

    # -- one run --------------------------------------------------------
    def _command(self, entry: dict, candidate: dict, run_base: Path) -> list[str]:
        config_path = (PROJECT_DIR / candidate["config"]).resolve()
        return [
            sys.executable,
            "implementation.py",
            "--paper",
            PAPER_NAME,
            "--config",
            str(config_path),
            *candidate["args"],
            "--seed",
            str(entry["seed"]),
            "--repetition",
            str(entry["repetition"]),
            "--sweep-id",
            self.sweep_id,
            "--outdir",
            str(run_base),
        ]

    def _progress_from_log(self, run_base: Path) -> dict | None:
        run_dirs = sorted(run_base.glob("run_*"))
        if not run_dirs:
            return None
        log_path = run_dirs[-1] / "run.log"
        snapshot_path = run_dirs[-1] / "config_snapshot.json"
        if not log_path.is_file() or not snapshot_path.is_file():
            return None
        try:
            epochs = int(json.loads(snapshot_path.read_text())["training"]["epochs"])
        except (KeyError, ValueError, json.JSONDecodeError):
            return None
        done = log_path.read_text(encoding="utf-8").count("TRAIN_EPOCH_COMPLETED")
        return {"current": min(done, epochs), "total": epochs, "unit": "epoch"}

    def _execute(self, entry: dict) -> None:
        candidate = next(
            item for item in self.plan["candidates"] if item["label"] == entry["label"]
        )
        run_base = self.sweep_dir / "runs" / f"{entry['label']}_seed{entry['seed']}"
        command = self._command(entry, candidate, run_base)
        environment = {
            **os.environ,
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "PYTHONUNBUFFERED": "1",
        }
        with self.lock:
            entry.update(
                status="RUNNING",
                attempt=entry["attempt"] + 1,
                command=" ".join(command),
            )
            logger.info(
                "CANDIDATE_STARTED | run_id=%s_seed%d | candidate=%s | seed=%d | "
                "attempt=%d",
                entry["label"],
                entry["seed"],
                entry["label"],
                entry["seed"],
                entry["attempt"],
            )
            self._write_status()
        log_file = (
            self.sweep_dir / "runs" / f"{entry['label']}_seed{entry['seed']}.stdout"
        )
        log_file.parent.mkdir(parents=True, exist_ok=True)
        with log_file.open("w", encoding="utf-8") as sink:
            process = subprocess.Popen(
                command,
                cwd=REPO_ROOT,
                env=environment,
                stdout=sink,
                stderr=subprocess.STDOUT,
            )
            while process.poll() is None:
                time.sleep(POLL_SECONDS)
                progress = self._progress_from_log(run_base)
                if progress is not None:
                    with self.lock:
                        entry["progress"] = progress
                        self._write_status()
        self._finish(entry, run_base, process.returncode)

    def _finish(self, entry: dict, run_base: Path, returncode: int) -> None:
        failure = None
        run_dirs = sorted(run_base.glob("run_*"))
        if returncode != 0:
            failure = f"implementation.py exited with status {returncode}"
        elif len(run_dirs) != 1:
            failure = f"expected exactly one run directory, found {len(run_dirs)}"
        else:
            run_dir = run_dirs[0]
            try:
                run_status = json.loads((run_dir / "run_status.json").read_text())
                json.loads((run_dir / "metrics.json").read_text())
                if run_status["status"] != "COMPLETED":
                    failure = f"run status is {run_status['status']}"
            except (OSError, ValueError, KeyError) as exc:
                failure = f"unreadable run artifacts: {exc}"
        with self.lock:
            entry["returncode"] = returncode
            entry.pop("progress", None)
            if run_dirs:
                run_dir = run_dirs[-1]
                entry.update(
                    run_dir=self._relative(run_dir),
                    run_log=self._relative(run_dir / "run.log"),
                    run_status=self._relative(run_dir / "run_status.json"),
                    config_path=self._relative(run_dir / "config_snapshot.json"),
                    metrics_path=self._relative(run_dir / "metrics.json"),
                )
                if (run_dir / "run_status.json").is_file():
                    stored = json.loads((run_dir / "run_status.json").read_text())
                    entry.update(run_id=stored["run_id"], candidate=stored["candidate"])
            if failure is None:
                entry["status"] = "COMPLETED"
                logger.info(
                    "CANDIDATE_COMPLETED | run_id=%s | metrics=%s",
                    entry["run_id"],
                    entry["metrics_path"],
                )
            else:
                entry["status"] = "FAILED"
                entry["error"] = failure
                entry["run_id"] = (
                    entry["run_id"] or f"{entry['label']}_seed{entry['seed']}"
                )
                for key in (
                    "run_dir",
                    "run_log",
                    "run_status",
                    "config_path",
                    "metrics_path",
                ):
                    entry[key] = entry[key] or ""
                logger.error(
                    "CANDIDATE_FAILED | run_id=%s | reason=%s", entry["run_id"], failure
                )
            self._write_status()

    # -- sweep ----------------------------------------------------------
    def run(self) -> str:
        """Execute every planned run and return the terminal sweep status."""
        self.sweep_dir.mkdir(parents=True, exist_ok=False)
        configure_logging(self.sweep_dir / "sweep.log")
        write_json(self.sweep_dir / "sweep_plan.json", self.plan)
        self.status["runs"] = self._planned_entries()
        self._write_status()
        logger.info(
            "SWEEP_STARTED | sweep_id=%s | expected_runs=%d | workers=%d | commit=%s "
            "| dirty=%s",
            self.sweep_id,
            self.status["expected_runs"],
            self.workers,
            self.status["code"]["commit"],
            self.status["code"]["dirty"],
        )
        try:
            with ThreadPoolExecutor(max_workers=self.workers) as pool:
                for future in [
                    pool.submit(self._execute, e) for e in self.status["runs"]
                ]:
                    future.result()
            summary = summarize(self.sweep_dir, self.status, self.plan)
            write_json(self.sweep_dir / "summary.json", summary)
            self.status["summary_path"] = "summary.json"
            terminal = "COMPLETED" if summary["complete_sweep"] else "PARTIAL"
        except Exception as exc:
            self.status.update(
                status="FAILED",
                completed_at=utc_now(),
                error={"type": type(exc).__name__, "message": str(exc)},
            )
            self._write_status()
            logger.exception("SWEEP_FAILED | sweep_id=%s", self.sweep_id)
            raise
        self.status.update(status=terminal, completed_at=utc_now())
        self._write_status()
        event = "SWEEP_COMPLETED" if terminal == "COMPLETED" else "SWEEP_PARTIAL"
        logger.info(
            "%s | summary=summary.json | selected=none (descriptive sweep)", event
        )
        return terminal


def _comparable_config(config: dict) -> dict:
    config = json.loads(json.dumps(config))
    for key in _PER_RUN_CONFIG_KEYS:
        config.pop(key, None)
    for key in _PER_RUN_EXPERIMENT_KEYS:
        config.get("experiment", {}).pop(key, None)
    return config


def _aggregate(values: list[float]) -> dict:
    return {
        "n": len(values),
        "mean": statistics.fmean(values),
        "std": statistics.stdev(values) if len(values) > 1 else None,
        "min": min(values),
        "max": max(values),
        "values": values,
    }


def summarize(sweep_dir: Path, status: dict, plan: dict) -> dict:
    """Aggregate the structured metrics of every completed run.

    Missing, failed, non-finite, duplicate or incomparable runs make the sweep
    partial; they are listed and excluded from the aggregates.

    Parameters
    ----------
    sweep_dir : pathlib.Path
        Sweep directory; entry paths in ``status`` are relative to it.
    status : dict
        Parsed ``sweep_status.json`` content with terminal run entries.
    plan : dict
        The sweep plan.

    Returns
    -------
    dict
        Per-candidate aggregates, coverage counts, the problems found and
        ``complete_sweep`` (true only when observed coverage equals the plan).
    """
    problems: list[str] = []
    expected = {
        (candidate["label"], seed)
        for candidate in plan["candidates"]
        for seed in plan["seeds"]
    }
    observed: dict[tuple[str, int], dict] = {}
    codes = set()
    configs: dict[str, list[dict]] = {}
    for entry in status["runs"]:
        key = (entry["label"], entry["seed"])
        if entry["status"] != "COMPLETED":
            problems.append(f"{key} status {entry['status']}: {entry.get('error')}")
            continue
        if key in observed:
            problems.append(f"{key} observed twice")
            continue
        metrics = json.loads((sweep_dir / entry["metrics_path"]).read_text())
        run_status = json.loads((sweep_dir / entry["run_status"]).read_text())
        config = json.loads((sweep_dir / entry["config_path"]).read_text())
        if not _all_finite(metrics.get("curves", {})):
            problems.append(f"{key} has non-finite curves")
            continue
        observed[key] = metrics
        codes.add(json.dumps(run_status["code"], sort_keys=True))
        configs.setdefault(entry["label"], []).append(_comparable_config(config))
    if len(codes) > 1:
        problems.append(f"runs used different code states: {sorted(codes)}")
    for label, group in configs.items():
        if any(item != group[0] for item in group):
            problems.append(f"candidate {label} has differing configurations")
    missing = sorted(expected - set(observed))
    if missing:
        problems.append(f"missing runs: {missing}")

    candidates = {}
    for candidate in plan["candidates"]:
        label = candidate["label"]
        runs = [
            observed[(label, seed)]
            for seed in plan["seeds"]
            if (label, seed) in observed
        ]
        record = {
            "successful_runs": len(runs),
            "expected_runs": len(plan["seeds"]),
            "seeds": [seed for seed in plan["seeds"] if (label, seed) in observed],
        }
        if runs and runs[0]["kind"] == "classification":
            record["layers"] = runs[0]["model"]["layers"]
            record["parameter_count"] = runs[0]["model"]["parameter_count"]
            for rule in runs[0]["selection_rules"]:
                record[rule] = {
                    metric: _aggregate(
                        [r["selection_rules"][rule][metric] for r in runs]
                    )
                    for metric in ("test_accuracy", "validation_accuracy", "epoch")
                }
        elif runs:
            record["layers"] = runs[0]["model"]["layers"]
            record["target"] = runs[0]["target"]
            for metric in (
                "final_mse",
                "best_mse",
                "polynomial_least_squares_mse",
                "target_variance",
                "final_unexplained_variance_fraction",
                "best_unexplained_variance_fraction",
            ):
                if metric in runs[0]:
                    record[metric] = _aggregate([r[metric] for r in runs])
        record["paper_test_accuracy"] = plan.get("paper_test_accuracy", {}).get(label)
        candidates[label] = record
    return {
        "schema_version": SCHEMA_VERSION,
        "sweep_id": status["sweep_id"],
        "plan_name": plan["name"],
        "description": plan["description"],
        "expected_runs": len(expected),
        "successful_runs": len(observed),
        "complete_sweep": not problems,
        "coverage": "COMPLETE SWEEP" if not problems else "PARTIAL SWEEP",
        "problems": problems,
        "selection": "none; descriptive sweep over the candidates",
        "primary_metric": "best_validation test_accuracy (classification) or "
        "final_mse (regression); std is the sample standard deviation over seeds",
        "candidates": candidates,
    }


def _all_finite(node: object) -> bool:
    if isinstance(node, dict):
        return all(_all_finite(value) for value in node.values())
    if isinstance(node, list):
        return all(_all_finite(value) for value in node)
    if isinstance(node, float):
        return math.isfinite(node)
    return True


def main(argv: list[str] | None = None) -> int:
    """Run one sweep from a plan file and return a process exit code."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--workers", type=int, required=True)
    args = parser.parse_args(argv)
    plan = load_plan(args.plan if args.plan.is_absolute() else PROJECT_DIR / args.plan)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    sweep_dir = args.outdir.resolve() / f"sweep_{plan['name']}_{stamp}"
    terminal = SweepCoordinator(plan, sweep_dir, args.workers).run()
    return 0 if terminal == "COMPLETED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
