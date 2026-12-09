"""Run one predeclared sweep of shared-runtime runs in parallel worker processes.

Usage (from the repository root or the paper folder)::

    python papers/QCS_quantum_sensing/utils/run_sweep.py \
        papers/QCS_quantum_sensing/configs/sweeps/<sweep_id>.json --workers 8

The plan file lists candidates (a base config plus overrides) and the seeds of each
candidate. For every (candidate, seed) the coordinator writes the merged config to
``<sweep_dir>/configs/``, launches ``implementation.py`` in its own process with
one BLAS/OpenMP thread, and gives it its own ``--outdir`` under
``<sweep_dir>/runs/`` so that run directories never collide. Workers write only
their own ``run.log``; the coordinator alone writes ``sweep.log`` and
``sweep_status.json`` (experiment-logging contract). At the end it calls
:func:`utils.summarize_sweep.summarize` to build the summary from the structured
``metrics.json`` artifacts.

A run is ``COMPLETED`` only when its ``run_status.json`` says ``COMPLETED`` and its
``metrics.json`` is readable. Failed runs are not retried automatically: each
planned run gets one attempt per sweep launch, and a relaunch is a separate,
recorded attempt (LOG.md sweep ledger).
"""

from __future__ import annotations

import argparse
import copy
import datetime as dt
import hashlib
import json
import logging
import os
import subprocess
import sys
import time
from pathlib import Path

PAPER_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = PAPER_DIR.parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(PAPER_DIR))

from lib.data import load_task  # noqa: E402
from lib.experiment_logging import (  # noqa: E402
    configure_logging,
    git_state,
    sweep_progress,
    utc_now,
    write_json,
)
from utils.summarize_sweep import summarize  # noqa: E402

from runtime_lib.config import deep_update, load_config  # noqa: E402

logger = logging.getLogger("sweep")
_SCHEMA_VERSION = 1
_POLL_SECONDS = 15


def code_fingerprint() -> str:
    """SHA-256 over the paper's ``lib/`` sources and ``cli.json`` (the paper folder is untracked)."""
    digest = hashlib.sha256()
    for path in sorted([*PAPER_DIR.glob("lib/*.py"), PAPER_DIR / "cli.json"]):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def resolved_config(plan: dict, candidate: dict) -> dict:
    """Defaults + base config + plan-wide overrides + candidate overrides."""
    cfg = load_config(PAPER_DIR / "configs" / "defaults.json")
    cfg = deep_update(cfg, load_config(PAPER_DIR / candidate["base_config"]))
    cfg = deep_update(cfg, copy.deepcopy(plan.get("common_overrides", {})))
    return deep_update(cfg, copy.deepcopy(candidate.get("overrides", {})))


def planned_runs(plan: dict, sweep_dir: Path) -> list[dict]:
    """Expand the plan into one entry per (candidate, seed), in plan order."""
    runs = []
    for candidate in plan["candidates"]:
        for repetition, seed in enumerate(candidate.get("seeds", plan["seeds"])):
            key = f"{candidate['name']}_s{seed}"
            runs.append(
                {
                    "run_id": key,
                    "candidate": candidate["name"],
                    "seed": seed,
                    "repetition": repetition,
                    "status": "PLANNED",
                    "run_dir": None,
                    "run_log": None,
                    "run_status": None,
                    "config_path": None,
                    "metrics_path": None,
                    "attempt": 1,
                    "_key": key,
                    "_candidate_spec": candidate,
                    "_outdir": sweep_dir / "runs" / key,
                }
            )
    return runs


def _public(status: dict) -> dict:
    return {
        **status,
        "runs": [
            {k: v for k, v in run.items() if not k.startswith("_")}
            for run in status["runs"]
        ],
    }


def _relative(path: Path, sweep_dir: Path) -> str:
    return os.path.relpath(path, sweep_dir)


def _find_run_dir(outdir: Path) -> Path | None:
    found = sorted(outdir.glob("run_*"))
    return found[0] if found else None


def _epoch_progress(run: dict, cfg: dict) -> dict | None:
    if cfg["experiment"]["type"] != "qubit_classification":
        return None
    training = cfg["training"]
    total = (
        int(training["num_models"])
        * int(training["num_rounds"])
        * int(training["epochs_per_round"])
    )
    current = 0
    if run["_run_dir"] is not None and (run["_run_dir"] / "run.log").exists():
        # Progress display only; scientific values never come from logs.
        text = (run["_run_dir"] / "run.log").read_text(
            encoding="utf-8", errors="ignore"
        )
        current = text.count("TRAIN_EPOCH_COMPLETED")
    return {"current": current, "total": total, "unit": "epoch"}


def _finalize_run(run: dict, sweep_dir: Path, return_code: int) -> None:
    run_dir = run["_run_dir"] or _find_run_dir(run["_outdir"])
    run["_run_dir"] = run_dir
    if run_dir is None:
        run["status"] = "FAILED"
        run["error"] = (
            f"worker exited with code {return_code} before creating a run directory"
        )
        return
    run.update(
        run_dir=_relative(run_dir, sweep_dir),
        run_log=_relative(run_dir / "run.log", sweep_dir),
        run_status=_relative(run_dir / "run_status.json", sweep_dir),
        config_path=_relative(run_dir / "config_snapshot.json", sweep_dir),
        metrics_path=_relative(run_dir / "metrics.json", sweep_dir),
    )
    try:
        run_status = json.loads(
            (run_dir / "run_status.json").read_text(encoding="utf-8")
        )
        json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        run["status"] = "FAILED"
        run["error"] = f"{type(exc).__name__}: {exc} (worker exit code {return_code})"
        return
    run["run_id"] = run_status["run_id"]
    if return_code == 0 and run_status["status"] == "COMPLETED":
        run["status"] = "COMPLETED"
    else:
        run["status"] = "FAILED"
        run["error"] = run_status.get("error") or f"worker exit code {return_code}"


def run_sweep(plan_path: Path, workers: int, data_root: str | None) -> Path:
    """Execute the plan and return the sweep directory."""
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    timestamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    sweep_dir = PAPER_DIR / "outdir" / "sweeps" / f"{plan['sweep_id']}_{timestamp}"
    (sweep_dir / "configs").mkdir(parents=True)
    (sweep_dir / "workers").mkdir()
    write_json(sweep_dir / "plan.json", plan)
    configure_logging(sweep_dir / "sweep.log")

    status = {
        "schema_version": _SCHEMA_VERSION,
        "sweep_id": plan["sweep_id"],
        "status": "RUNNING",
        "started_at": utc_now(),
        "completed_at": None,
        "code": {**git_state(REPO_ROOT), "paper_code_sha256": code_fingerprint()},
        "plan_path": "plan.json",
        "expected_runs": 0,
        "runs": planned_runs(plan, sweep_dir),
        "summary_path": None,
        "selected_candidates": [],
        "error": None,
    }
    status["expected_runs"] = len(status["runs"])
    write_json(sweep_dir / "sweep_status.json", _public(status))
    logger.info(
        "SWEEP_STARTED | sweep_id=%s | expected_runs=%d | workers=%d | paper_code_sha256=%s",
        plan["sweep_id"],
        status["expected_runs"],
        workers,
        status["code"]["paper_code_sha256"],
    )

    try:
        for run in status["runs"]:
            cfg = resolved_config(plan, run["_candidate_spec"])
            cfg["run"] = {
                "sweep_id": plan["sweep_id"],
                "candidate": run["candidate"],
                "repetition": run["repetition"],
            }
            if data_root is not None:
                cfg["data_root"] = data_root
            run["_cfg"] = cfg
            run["_config_file"] = sweep_dir / "configs" / f"{run['_key']}.json"
            write_json(run["_config_file"], cfg)
            run["_run_dir"] = None
        # Generate every task cache once, before workers start, so that parallel
        # workers never race on writing the same .npz file.
        seen = set()
        for run in status["runs"]:
            task_id = json.dumps(run["_cfg"]["task"], sort_keys=True)
            if task_id not in seen:
                seen.add(task_id)
                task_cfg = copy.deepcopy(run["_cfg"])
                task_cfg.setdefault("data_root", str(REPO_ROOT / "data"))
                _, cache_path = load_task(task_cfg)
                logger.info("DATASET_READY | cache=%s", cache_path.name)

        env = {
            **os.environ,
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "VECLIB_MAXIMUM_THREADS": "1",
        }
        pending = list(status["runs"])
        active: list[tuple[dict, subprocess.Popen, object]] = []
        while pending or active:
            while pending and len(active) < workers:
                run = pending.pop(0)
                command = [
                    sys.executable,
                    str(REPO_ROOT / "implementation.py"),
                    "--paper",
                    "QCS_quantum_sensing",
                    "--config",
                    str(run["_config_file"]),
                    "--seed",
                    str(run["seed"]),
                    "--outdir",
                    str(run["_outdir"]),
                ]
                run["command"] = " ".join(command)
                handle = (sweep_dir / "workers" / f"{run['_key']}.out").open("w")
                process = subprocess.Popen(
                    command,
                    cwd=REPO_ROOT,
                    env=env,
                    stdout=handle,
                    stderr=subprocess.STDOUT,
                )
                run["status"] = "RUNNING"
                run["started_at"] = utc_now()
                active.append((run, process, handle))
                logger.info(
                    "CANDIDATE_STARTED | run_id=%s | candidate=%s | seed=%d | pid=%d",
                    run["_key"],
                    run["candidate"],
                    run["seed"],
                    process.pid,
                )
                write_json(sweep_dir / "sweep_status.json", _public(status))
            time.sleep(_POLL_SECONDS)
            still_active = []
            for run, process, handle in active:
                if run["_run_dir"] is None:
                    run["_run_dir"] = _find_run_dir(run["_outdir"])
                progress = _epoch_progress(run, run["_cfg"])
                if progress is not None:
                    run["progress"] = progress
                return_code = process.poll()
                if return_code is None:
                    still_active.append((run, process, handle))
                    continue
                handle.close()
                _finalize_run(run, sweep_dir, return_code)
                run["completed_at"] = utc_now()
                if run["status"] == "COMPLETED":
                    logger.info(
                        "CANDIDATE_COMPLETED | run_id=%s | candidate=%s | seed=%d | metrics=%s",
                        run["run_id"],
                        run["candidate"],
                        run["seed"],
                        run["metrics_path"],
                    )
                else:
                    logger.error(
                        "CANDIDATE_FAILED | run_id=%s | candidate=%s | seed=%d | error=%s",
                        run["run_id"],
                        run["candidate"],
                        run["seed"],
                        run.get("error"),
                    )
            active = still_active
            write_json(sweep_dir / "sweep_status.json", _public(status))
            logger.info("SWEEP_PROGRESS | %s", sweep_progress(_public(status)))

        summary = summarize(sweep_dir, _public(status))
        status["summary_path"] = "summary.json"
        status["selected_candidates"] = summary["selected_candidates"]
        status["status"] = "COMPLETED" if summary["complete_sweep"] else "PARTIAL"
        status["completed_at"] = utc_now()
        write_json(sweep_dir / "sweep_status.json", _public(status))
        event = "SWEEP_COMPLETED" if summary["complete_sweep"] else "SWEEP_PARTIAL"
        logger.info(
            "%s | summary=summary.json | selected=%s | coverage=%d/%d",
            event,
            summary["selected_candidates"],
            summary["successful_runs"],
            summary["expected_runs"],
        )
    except Exception as exc:
        status.update(
            status="FAILED",
            completed_at=utc_now(),
            error={"type": type(exc).__name__, "message": str(exc)},
        )
        write_json(sweep_dir / "sweep_status.json", _public(status))
        logger.exception("SWEEP_FAILED | sweep_id=%s", plan["sweep_id"])
        raise
    return sweep_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "plan", type=Path, help="Sweep plan JSON (configs/sweeps/*.json)"
    )
    parser.add_argument(
        "--workers", type=int, required=True, help="Parallel worker processes"
    )
    parser.add_argument("--data-root", default=None, help="Shared data root override")
    args = parser.parse_args()
    sweep_dir = run_sweep(args.plan.resolve(), args.workers, args.data_root)
    print(sweep_dir)


if __name__ == "__main__":
    main()
