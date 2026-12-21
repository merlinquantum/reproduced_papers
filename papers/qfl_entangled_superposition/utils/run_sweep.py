"""Sweep coordinator: runs every (candidate, seed) pair as an isolated run.

Each planned run is one ``implementation.py`` subprocess with its own output
directory, so parallel workers never share a log. Only this coordinator writes
``sweep.log`` and ``sweep_status.json`` (experiment-logging contract). A run is
``COMPLETED`` only when its ``run_status.json`` says so and its ``metrics.json``
is readable with finite headline metrics. A failed run is recorded and kept; the
sweep is then ``PARTIAL``. There is no automatic retry.

Usage (from the paper directory)::

    python utils/run_sweep.py configs/sweeps/<plan>.json [--workers N]
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = PROJECT_DIR.parents[1]
sys.path.insert(0, str(PROJECT_DIR))
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from aggregate_sweep import get_metric, summarize, write_summary  # noqa: E402
from lib.experiment_logging import (  # noqa: E402
    configure_logging,
    git_state,
    sweep_progress,
    utc_now,
    write_json,
)

logger = logging.getLogger("run_sweep")
SCHEMA_VERSION = 1


def deep_merge(base: dict, extra: dict) -> dict:
    """Return ``base`` updated recursively with ``extra`` (inputs untouched)."""
    merged = copy.deepcopy(base)
    for key, value in extra.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("plan", type=Path)
    parser.add_argument("--workers", type=int, default=None)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    workers = args.workers or plan["workers"]

    stamp = time.strftime("%Y%m%d-%H%M%S")
    sweep_id = f"{plan['sweep_id']}_{stamp}"
    sweep_dir = PROJECT_DIR / "outdir" / f"sweep_{sweep_id}"
    sweep_dir.mkdir(parents=True)
    (sweep_dir / "plan.json").write_text(
        json.dumps({**plan, "sweep_id": plan["sweep_id"]}, indent=2), encoding="utf-8"
    )
    configure_logging(sweep_dir / "sweep.log", console=False)

    pairs = [(c, i, s) for c in plan["candidates"] for i, s in enumerate(plan["seeds"])]
    status = {
        "schema_version": SCHEMA_VERSION,
        "sweep_id": sweep_id,
        "status": "RUNNING",
        "started_at": utc_now(),
        "completed_at": None,
        "code": git_state(REPO_ROOT),
        "expected_runs": len(pairs),
        "runs": [],
        "summary_path": None,
        "selected_candidates": [],
        "error": None,
    }
    runs_by_id: dict[str, dict] = {}
    for candidate, repetition, seed in pairs:
        run_id = f"{candidate['name']}_s{seed}"
        entry = {
            "run_id": run_id,
            "candidate": {
                "name": candidate["name"],
                "overrides": candidate["overrides"],
            },
            "seed": seed,
            "repetition": repetition,
            "status": "PLANNED",
            "run_dir": None,
            "run_log": None,
            "run_status": None,
            "config_path": None,
            "metrics_path": None,
        }
        status["runs"].append(entry)
        runs_by_id[run_id] = entry

    lock = threading.Lock()

    def publish() -> None:
        write_json(sweep_dir / "sweep_status.json", status)
        if status["status"] == "RUNNING":
            logger.info("SWEEP_PROGRESS | %s", sweep_progress(status))

    logger.info(
        "SWEEP_STARTED | sweep_id=%s | expected_runs=%d | workers=%d",
        sweep_id,
        len(pairs),
        workers,
    )
    publish()

    def execute(item: tuple[dict, int, int]) -> None:
        candidate, repetition, seed = item
        run_id = f"{candidate['name']}_s{seed}"
        entry = runs_by_id[run_id]
        out_root = sweep_dir / "runs" / run_id
        overlay = deep_merge(
            candidate["overrides"],
            {
                "description": f"Sweep {sweep_id}, run {run_id} (generated overlay)",
                "seed": seed,
                "outdir": str(out_root),
                "sweep": {
                    "sweep_id": sweep_id,
                    "run_id": run_id,
                    "candidate": entry["candidate"],
                    "repetition": repetition,
                },
            },
        )
        overlay_path = sweep_dir / "overlays" / f"{run_id}.json"
        overlay_path.parent.mkdir(exist_ok=True)
        overlay_path.write_text(json.dumps(overlay, indent=2), encoding="utf-8")
        command = [
            sys.executable,
            str(REPO_ROOT / "implementation.py"),
            "--paper",
            PROJECT_DIR.name,
            "--config",
            str(overlay_path),
        ]
        env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
        with lock:
            entry["status"] = "RUNNING"
            entry["command"] = " ".join(command)
            logger.info(
                "CANDIDATE_STARTED | run_id=%s | candidate=%s",
                run_id,
                json.dumps(entry["candidate"]["name"]),
            )
            publish()
        completed = subprocess.run(
            command, env=env, capture_output=True, text=True, cwd=PROJECT_DIR
        )
        error = None
        try:
            if completed.returncode != 0:
                raise RuntimeError(
                    f"exit status {completed.returncode}: {completed.stderr.strip().splitlines()[-1:]}"
                )
            (run_dir,) = sorted(out_root.glob("run_*"))
            run_status = json.loads(
                (run_dir / "run_status.json").read_text(encoding="utf-8")
            )
            if run_status["status"] != "COMPLETED":
                raise RuntimeError(f"run status {run_status['status']}")
            metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
            get_metric(metrics, "final_test.accuracy[-1]")
            get_metric(metrics, "final_validation.accuracy[-1]")
            relative = run_dir.relative_to(sweep_dir)
            paths = {
                "run_dir": str(relative),
                "run_log": str(relative / run_status["log_path"]),
                "run_status": str(relative / "run_status.json"),
                "config_path": str(relative / run_status["config_path"]),
                "metrics_path": str(relative / run_status["metrics_path"]),
            }
        except Exception as exc:  # noqa: BLE001 - any failure makes the run FAILED
            error = f"{type(exc).__name__}: {exc}"
            paths = {}
        with lock:
            entry.update(paths)
            if error is None:
                entry["status"] = "COMPLETED"
                logger.info(
                    "CANDIDATE_COMPLETED | run_id=%s | metrics=%s",
                    run_id,
                    paths["metrics_path"],
                )
            else:
                entry["status"] = "FAILED"
                entry["error"] = error
                logger.error("CANDIDATE_FAILED | run_id=%s | error=%s", run_id, error)
            publish()

    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(execute, pairs))
        summary = summarize(sweep_dir, plan)
        write_summary(sweep_dir, summary)
        status["summary_path"] = "summary.json"
        selection = summary["selection"]
        if selection:
            status["selected_candidates"] = [
                group_result.get("selected") or group_result.get("tied")
                for group_result in selection["groups"].values()
            ]
        all_ok = all(run["status"] == "COMPLETED" for run in status["runs"])
        status["status"] = (
            "COMPLETED"
            if all_ok and summary["status"] == "COMPLETE SWEEP"
            else "PARTIAL"
        )
        status["completed_at"] = utc_now()
        write_json(sweep_dir / "sweep_status.json", status)
        event = (
            "SWEEP_COMPLETED" if status["status"] == "COMPLETED" else "SWEEP_PARTIAL"
        )
        logger.info(
            "%s | summary=%s | selected=%s",
            event,
            status["summary_path"],
            json.dumps(status["selected_candidates"]),
        )
    except Exception as exc:
        status.update(
            status="FAILED",
            completed_at=utc_now(),
            error={"type": type(exc).__name__, "message": str(exc)},
        )
        write_json(sweep_dir / "sweep_status.json", status)
        logger.exception("SWEEP_FAILED | sweep_id=%s", sweep_id)
        raise
    print(sweep_dir)


if __name__ == "__main__":
    main()
