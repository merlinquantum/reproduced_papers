"""Run one sweep plan: parallel single-run workers plus a logging coordinator.

Usage (from the repository root)::

    .venv/bin/python papers/sqfl_satellite_ground/utils/run_sweep.py \
        --plan papers/sqfl_satellite_ground/utils/sweep_plans/<plan>.json \
        --workers 4

Each planned (candidate, seed) becomes one call of the shared runtime,
``implementation.py --paper sqfl_satellite_ground --config <overlay> --seed <s>
--outdir <sweep_dir>/runs/<key>``, in its own process with one BLAS thread.
The overlay config is the candidate's experiment config with its overrides
and a ``sweep`` section (sweep_id, run_id, candidate, repetition) that the
runner copies into ``run_status.json``.

Artifacts in ``outdir/sweeps/<sweep_id>/`` (paper folder):
``plan.json`` (copy of the plan), ``sweep.log`` and ``sweep_status.json``
(written by this coordinator only), ``summary.json`` and ``summary.md``
(computed from the runs' ``metrics.json`` by ``lib.analysis.summarize_sweep``)
and ``runs/<key>/`` (overlay config, console output, the run directory).

A sweep directory is never reused: a second launch of the same plan fails.
Each planned run gets one attempt here; a failed run leaves the sweep
``PARTIAL`` and must be relaunched deliberately (see LOG.md retry policy).
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import subprocess
import sys
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = PROJECT_DIR.parents[1]
sys.path[:0] = [str(PROJECT_DIR), str(REPO_ROOT)]

from lib.analysis import (  # noqa: E402
    candidate_overlay,
    code_fingerprint,
    deep_merge,
    expand_plan,
    load_plan,
    summarize_sweep,
    summary_markdown,
)
from lib.experiment_logging import (  # noqa: E402
    configure_logging,
    git_state,
    sha256,
    sweep_progress,
    utc_now,
    write_json,
)

logger = logging.getLogger("sweep")
PAPER_NAME = PROJECT_DIR.name
STATUS_REFRESH_SECONDS = 10


def _relative(path: Path, sweep_dir: Path) -> str:
    return os.path.relpath(path, sweep_dir)


def _run_entry(run: dict, sweep_id: str) -> dict:
    key = f"c{run['candidate_index']:02d}_s{run['seed']}"
    return {
        "run_id": f"{sweep_id}-{key}",
        "key": key,
        "candidate": run["candidate"],
        "label": run["label"],
        "seed": run["seed"],
        "repetition": run["repetition"],
        "attempt": 1,
        "status": "PLANNED",
        "command": None,
        "run_dir": None,
        "run_log": None,
        "run_status": None,
        "config_path": None,
        "metrics_path": None,
        "started_at": None,
        "completed_at": None,
        "failure": None,
    }


def _prepare_run(entry: dict, sweep_dir: Path, sweep_id: str, device: str) -> list[str]:
    """Write the overlay config of one run and return its command."""
    run_root = sweep_dir / "runs" / entry["key"]
    run_root.mkdir(parents=True, exist_ok=False)
    overlay = candidate_overlay(entry["candidate"])
    overlay["sweep"] = {
        "sweep_id": sweep_id,
        "run_id": entry["run_id"],
        "candidate": entry["candidate"],
        "repetition": entry["repetition"],
    }
    overlay_path = run_root / "overlay_config.json"
    overlay_path.write_text(json.dumps(overlay, indent=2), encoding="utf-8")
    return [
        sys.executable,
        "implementation.py",
        "--paper",
        PAPER_NAME,
        "--config",
        str(overlay_path),
        "--seed",
        str(entry["seed"]),
        "--outdir",
        str(run_root),
        "--device",
        device,
    ]


def _execute(command: list[str], run_root: Path) -> int:
    environment = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    with open(run_root / "console.txt", "w", encoding="utf-8") as console:
        return subprocess.run(
            command,
            cwd=REPO_ROOT,
            env=environment,
            stdout=console,
            stderr=subprocess.STDOUT,
            check=False,
        ).returncode


def _find_run_dir(run_root: Path) -> Path | None:
    run_dirs = sorted(run_root.glob("run_*"))
    if len(run_dirs) > 1:
        raise RuntimeError(f"{run_root} holds {len(run_dirs)} run directories")
    return run_dirs[0] if run_dirs else None


def _attach_paths(entry: dict, run_dir: Path, sweep_dir: Path) -> None:
    entry["run_dir"] = _relative(run_dir, sweep_dir)
    entry["run_log"] = _relative(run_dir / "run.log", sweep_dir)
    entry["run_status"] = _relative(run_dir / "run_status.json", sweep_dir)
    entry["config_path"] = _relative(run_dir / "config_snapshot.json", sweep_dir)
    entry["metrics_path"] = _relative(run_dir / "metrics.json", sweep_dir)


def _verify_completed(entry: dict, return_code: int, sweep_dir: Path) -> str | None:
    """Return ``None`` if the run is verified complete, else the reason."""
    if return_code != 0:
        return f"exit code {return_code}"
    run_dir = _find_run_dir(sweep_dir / "runs" / entry["key"])
    if run_dir is None:
        return "no run directory"
    _attach_paths(entry, run_dir, sweep_dir)
    run_status = json.loads((run_dir / "run_status.json").read_text(encoding="utf-8"))
    if run_status["status"] != "COMPLETED":
        return f"run_status is {run_status['status']}"
    metrics_path = run_dir / "metrics.json"
    if sha256(metrics_path) != run_status["metrics_sha256"]:
        return "metrics.json hash differs from run_status"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    for name in ("final_test_accuracy", "final_validation_accuracy"):
        if not isinstance(metrics.get(name), (int, float)):
            return f"metrics.json has no numeric {name}"
    return None


def _refresh_progress(entries: list[dict], sweep_dir: Path, rounds: dict) -> None:
    for entry in entries:
        if entry["status"] != "RUNNING":
            continue
        run_dir = _find_run_dir(sweep_dir / "runs" / entry["key"])
        if run_dir is None or not (run_dir / "run.log").is_file():
            continue
        if entry["run_dir"] is None:
            _attach_paths(entry, run_dir, sweep_dir)
        log_text = (run_dir / "run.log").read_text(encoding="utf-8", errors="replace")
        entry["progress"] = {
            "current": log_text.count("TRAIN_ROUND_COMPLETED"),
            "total": rounds[entry["key"]],
            "unit": "round",
        }


def run_sweep(plan_path: Path, workers: int, device: str = "cpu") -> int:
    """Execute a sweep plan and return the process exit code (0 if complete)."""
    plan = load_plan(plan_path)
    sweep_id = plan["sweep_id"]
    sweep_dir = PROJECT_DIR / "outdir" / "sweeps" / sweep_id
    sweep_dir.mkdir(parents=True, exist_ok=False)
    (sweep_dir / "plan.json").write_text(json.dumps(plan, indent=2), encoding="utf-8")
    configure_logging(sweep_dir / "sweep.log")

    planned = expand_plan(plan)
    # Longest runs first (more local epochs) so the tail of the sweep is short.
    planned.sort(key=lambda run: -int(run["candidate"].get("training.local_epochs", 1)))
    entries = [_run_entry(run, sweep_id) for run in planned]
    defaults = json.loads(
        (PROJECT_DIR / "configs" / "defaults.json").read_text(encoding="utf-8")
    )
    rounds = {
        entry["key"]: deep_merge(defaults, candidate_overlay(entry["candidate"]))[
            "training"
        ]["rounds"]
        for entry in entries
    }
    status = {
        "schema_version": 1,
        "sweep_id": sweep_id,
        "purpose": plan["purpose"],
        "status": "RUNNING",
        "started_at": utc_now(),
        "completed_at": None,
        "code": git_state(PROJECT_DIR),
        "code_fingerprint_start": code_fingerprint(),
        "code_fingerprint_end": None,
        "plan_path": "plan.json",
        "plan_source": _relative(plan_path.resolve(), sweep_dir),
        "workers": workers,
        "expected_runs": len(entries),
        "runs": entries,
        "summary_path": None,
        "selected_candidates": [],
        "error": None,
    }
    status_path = sweep_dir / "sweep_status.json"
    write_json(status_path, status)
    logger.info(
        "SWEEP_STARTED | sweep_id=%s | expected_runs=%d | workers=%d | device=%s | commit=%s | dirty=%s",
        sweep_id,
        len(entries),
        workers,
        device,
        status["code"]["commit"],
        status["code"]["dirty"],
    )

    def worker(entry: dict) -> tuple[dict, int]:
        run_root = sweep_dir / "runs" / entry["key"]
        return entry, _execute(entry["command_list"], run_root)

    try:
        pending = list(entries)
        futures = {}
        with ThreadPoolExecutor(max_workers=workers) as pool:
            while pending or futures:
                while pending and len(futures) < workers:
                    entry = pending.pop(0)
                    entry["command_list"] = _prepare_run(
                        entry, sweep_dir, sweep_id, device
                    )
                    entry["command"] = " ".join(entry["command_list"])
                    entry["status"] = "RUNNING"
                    entry["started_at"] = utc_now()
                    logger.info(
                        "CANDIDATE_STARTED | run_id=%s | candidate=%s | seed=%d",
                        entry["run_id"],
                        entry["label"],
                        entry["seed"],
                    )
                    futures[pool.submit(worker, entry)] = entry
                done, _ = wait(
                    futures, timeout=STATUS_REFRESH_SECONDS, return_when=FIRST_COMPLETED
                )
                for future in done:
                    entry, return_code = future.result()
                    del futures[future]
                    entry.pop("command_list")
                    entry.pop("progress", None)
                    entry["completed_at"] = utc_now()
                    failure = _verify_completed(entry, return_code, sweep_dir)
                    if failure is None:
                        entry["status"] = "COMPLETED"
                        logger.info(
                            "CANDIDATE_COMPLETED | run_id=%s | metrics=%s",
                            entry["run_id"],
                            entry["metrics_path"],
                        )
                    else:
                        entry["status"] = "FAILED"
                        entry["failure"] = failure
                        logger.error(
                            "CANDIDATE_FAILED | run_id=%s | reason=%s | console=%s",
                            entry["run_id"],
                            failure,
                            _relative(
                                sweep_dir / "runs" / entry["key"] / "console.txt",
                                sweep_dir,
                            ),
                        )
                _refresh_progress(entries, sweep_dir, rounds)
                write_json(status_path, status)
                logger.info("SWEEP_PROGRESS | %s", sweep_progress(status))

        status["code_fingerprint_end"] = code_fingerprint()
        write_json(status_path, status)
        summary = summarize_sweep(sweep_dir)
        summary_path = sweep_dir / "summary.json"
        write_json(summary_path, summary)
        (sweep_dir / "summary.md").write_text(
            summary_markdown(summary), encoding="utf-8"
        )
        selected = summary["selection"].get("selected_candidate")
        status.update(
            summary_path="summary.json",
            selected_candidates=[selected] if selected else [],
            completed_at=utc_now(),
            status="COMPLETED" if summary["verdict"] == "COMPLETE SWEEP" else "PARTIAL",
        )
        write_json(status_path, status)
        if status["status"] == "COMPLETED":
            logger.info(
                "SWEEP_COMPLETED | summary=%s | selected=%s",
                "summary.json",
                summary["selection"].get("selected_label"),
            )
            return 0
        logger.warning(
            "SWEEP_PARTIAL | summary=%s | missing=%d | problems=%s",
            "summary.json",
            len(summary["missing_runs"]),
            summary["problems"],
        )
        return 1
    except Exception as exc:
        status.update(
            status="FAILED",
            completed_at=utc_now(),
            error={"type": type(exc).__name__, "message": str(exc)},
        )
        write_json(status_path, status)
        logger.exception("SWEEP_FAILED | sweep_id=%s", sweep_id)
        return 2


def main() -> int:
    """Parse arguments and run the sweep."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--plan", type=Path, required=True, help="Sweep plan JSON")
    parser.add_argument("--workers", type=int, required=True, help="Parallel runs")
    parser.add_argument(
        "--device",
        default="cpu",
        help="Torch device passed to every run, e.g. cuda:0 on a GPU machine. Default value is cpu.",
    )
    args = parser.parse_args()
    return run_sweep(args.plan, args.workers, args.device)


if __name__ == "__main__":
    raise SystemExit(main())
