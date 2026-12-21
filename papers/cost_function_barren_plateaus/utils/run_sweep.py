"""Launch a sweep of runs through the shared runtime and record sweep evidence.

Usage (from the repository root)::

    python papers/cost_function_barren_plateaus/utils/run_sweep.py \
        --sweep papers/cost_function_barren_plateaus/configs/sweeps/e3_fig5_reduced.json \
        --workers 8

A sweep spec (``configs/sweeps/*.json``) names a base config, a grid of
dotted config paths, the seeds, and optional fixed overrides. Each
candidate x seed becomes one run of ``implementation.py`` with its own
merged config file and its own ``--outdir``, so parallel runs never share a
run directory or a log handler. The coordinator alone writes
``sweep.log``, ``sweep_status.json`` and ``summary.json`` under
``outdir/sweeps/<sweep_id>/``; every path in them is relative to that folder.
"""

from __future__ import annotations

import argparse
import copy
import datetime as dt
import itertools
import json
import logging
import os
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = PROJECT_DIR.parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))
if str(PROJECT_DIR.parent) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR.parent))

from cost_function_barren_plateaus.lib.experiment_logging import (  # noqa: E402
    configure_logging,
    git_state,
    sweep_progress,
    utc_now,
    write_json,
)

logger = logging.getLogger("run_sweep")
SWEEP_SCHEMA_VERSION = 1
POLL_SECONDS = 5.0


def set_dotted(config: dict, dotted_path: str, value) -> None:
    """Set ``config["a"]["b"] = value`` for ``dotted_path = "a.b"``."""
    keys = dotted_path.split(".")
    node = config
    for key in keys[:-1]:
        node = node.setdefault(key, {})
    node[keys[-1]] = value


def build_candidates(spec: dict) -> list[dict]:
    """Expand the grid x seeds into candidate dicts (deterministic order)."""
    grid = spec["grid"]
    names = list(grid)
    candidates = []
    for values in itertools.product(*(grid[name] for name in names)):
        candidate = dict(zip(names, values))
        for repetition, seed in enumerate(spec["seeds"]):
            label = "_".join(
                f"{name.split('.')[-1]}-{value}" for name, value in candidate.items()
            )
            candidates.append(
                {
                    "run_key": f"{label}_seed-{seed}",
                    "candidate": candidate,
                    "seed": int(seed),
                    "repetition": repetition,
                }
            )
    return candidates


def merged_config(spec: dict, base: dict, entry: dict, sweep_id: str) -> dict:
    """Base config + fixed overrides + candidate values + seed and sweep metadata."""
    config = copy.deepcopy(base)
    for dotted_path, value in spec["fixed"].items():
        set_dotted(config, dotted_path, value)
    for dotted_path, value in entry["candidate"].items():
        set_dotted(config, dotted_path, value)
    config["seed"] = entry["seed"]
    config["sweep"] = {
        "sweep_id": sweep_id,
        "candidate": entry["candidate"],
        "repetition": entry["repetition"],
    }
    return config


class SweepCoordinator:
    """Owns ``sweep_status.json``; all writes happen under one lock."""

    def __init__(self, sweep_dir: Path, status: dict) -> None:
        self.sweep_dir = sweep_dir
        self.status = status
        self.lock = threading.Lock()

    def write(self) -> None:
        write_json(self.sweep_dir / "sweep_status.json", self.status)
        if self.status["status"] == "RUNNING":
            logger.info("SWEEP_PROGRESS | %s", sweep_progress(self.status))

    def update_run(self, index: int, **fields) -> None:
        with self.lock:
            self.status["runs"][index].update(fields)
            self.write()


def find_run_dir(candidate_outdir: Path) -> Path | None:
    """Return the single ``run_*`` directory the runtime created, if any."""
    run_dirs = sorted(candidate_outdir.glob("run_*"))
    if len(run_dirs) > 1:
        raise RuntimeError(
            f"Expected one run directory in {candidate_outdir}, found {run_dirs}"
        )
    return run_dirs[0] if run_dirs else None


def run_candidate(
    coordinator: SweepCoordinator, index: int, config_path: Path, python: str
) -> None:
    """Run one candidate through the shared runtime and record its terminal status."""
    entry = coordinator.status["runs"][index]
    candidate_outdir = coordinator.sweep_dir / "runs" / entry["run_key"]
    candidate_outdir.mkdir(parents=True, exist_ok=True)
    coordinator.update_run(index, status="RUNNING")
    logger.info(
        "CANDIDATE_STARTED | run_key=%s | candidate=%s | seed=%s",
        entry["run_key"],
        entry["candidate"],
        entry["seed"],
    )
    command = [
        python,
        str(REPOSITORY_ROOT / "implementation.py"),
        "--paper",
        PROJECT_DIR.name,
        "--config",
        str(config_path),
        "--outdir",
        str(candidate_outdir),
    ]
    with (candidate_outdir / "console.log").open("w", encoding="utf-8") as console:
        return_code = subprocess.call(
            command, cwd=REPOSITORY_ROOT, stdout=console, stderr=subprocess.STDOUT
        )
    run_dir = find_run_dir(candidate_outdir)
    run_status = {}
    if run_dir is not None and (run_dir / "run_status.json").exists():
        run_status = json.loads(
            (run_dir / "run_status.json").read_text(encoding="utf-8")
        )
    relative = (
        (lambda name: str((run_dir / name).relative_to(coordinator.sweep_dir)))
        if run_dir
        else (lambda name: None)
    )
    completed = return_code == 0 and run_status.get("status") == "COMPLETED"
    coordinator.update_run(
        index,
        status="COMPLETED" if completed else "FAILED",
        run_id=run_status.get("run_id"),
        run_dir=str(run_dir.relative_to(coordinator.sweep_dir)) if run_dir else None,
        run_log=relative("run.log"),
        run_status=relative("run_status.json"),
        config_path=relative("config_snapshot.json"),
        metrics_path=relative("metrics.json") if completed else None,
        return_code=return_code,
    )
    if completed:
        logger.info(
            "CANDIDATE_COMPLETED | run_key=%s | metrics=%s",
            entry["run_key"],
            relative("metrics.json"),
        )
    else:
        logger.error(
            "CANDIDATE_FAILED | run_key=%s | return_code=%s | error=%s",
            entry["run_key"],
            return_code,
            run_status.get("error"),
        )


def poll_progress(coordinator: SweepCoordinator, stop: threading.Event) -> None:
    """Copy each running run's natural progress into the sweep status."""
    while not stop.wait(POLL_SECONDS):
        changed = False
        with coordinator.lock:
            for entry in coordinator.status["runs"]:
                if entry["status"] != "RUNNING":
                    continue
                run_dir = find_run_dir(
                    coordinator.sweep_dir / "runs" / entry["run_key"]
                )
                if run_dir is None or not (run_dir / "run_status.json").exists():
                    continue
                try:
                    progress = json.loads(
                        (run_dir / "run_status.json").read_text(encoding="utf-8")
                    ).get("progress")
                except json.JSONDecodeError:
                    continue
                if progress and progress != entry.get("progress"):
                    entry["progress"] = progress
                    changed = True
            if changed:
                coordinator.write()


def write_summary(coordinator: SweepCoordinator) -> str:
    """Collect every completed run's metrics into ``summary.json`` (no ranking)."""
    records = []
    for entry in coordinator.status["runs"]:
        record = {
            key: entry.get(key)
            for key in (
                "run_key",
                "run_id",
                "candidate",
                "seed",
                "repetition",
                "status",
            )
        }
        if entry["status"] == "COMPLETED":
            metrics_path = coordinator.sweep_dir / entry["metrics_path"]
            record["metrics"] = json.loads(metrics_path.read_text(encoding="utf-8"))
        records.append(record)
    summary_path = coordinator.sweep_dir / "summary.json"
    write_json(
        summary_path, {"sweep_id": coordinator.status["sweep_id"], "runs": records}
    )
    logger.info("ARTIFACT_WRITTEN | path=summary.json | runs=%d", len(records))
    return "summary.json"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sweep", required=True, type=Path, help="Sweep spec JSON")
    parser.add_argument(
        "--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1)
    )
    parser.add_argument(
        "--python", default=sys.executable, help="Interpreter for the runs"
    )
    args = parser.parse_args(argv)

    spec = json.loads(args.sweep.read_text(encoding="utf-8"))
    base_path = PROJECT_DIR / spec["base_config"]
    base = json.loads(base_path.read_text(encoding="utf-8"))
    sweep_id = f"{spec['sweep_name']}_{dt.datetime.now().strftime('%Y%m%d-%H%M%S')}"
    sweep_dir = PROJECT_DIR / "outdir" / "sweeps" / sweep_id
    (sweep_dir / "configs").mkdir(parents=True, exist_ok=False)
    configure_logging(sweep_dir / "sweep.log")

    entries = build_candidates(spec)
    config_paths = []
    for entry in entries:
        config_path = sweep_dir / "configs" / f"{entry['run_key']}.json"
        config_path.write_text(
            json.dumps(merged_config(spec, base, entry, sweep_id), indent=2),
            encoding="utf-8",
        )
        config_paths.append(config_path)
    write_json(sweep_dir / "sweep_spec.json", spec)

    status = {
        "schema_version": SWEEP_SCHEMA_VERSION,
        "sweep_id": sweep_id,
        "status": "RUNNING",
        "started_at": utc_now(),
        "completed_at": None,
        "code": git_state(REPOSITORY_ROOT),
        "expected_runs": len(entries),
        "runs": [
            {
                **entry,
                "run_id": None,
                "status": "PLANNED",
                "run_dir": None,
                "run_log": None,
                "run_status": None,
                "config_path": None,
                "metrics_path": None,
                "sweep_config": str(path.relative_to(sweep_dir)),
            }
            for entry, path in zip(entries, config_paths)
        ],
        "summary_path": None,
        "selected_candidates": [],
        "selection_rule": spec.get("selection_rule"),
        "error": None,
    }
    coordinator = SweepCoordinator(sweep_dir, status)
    coordinator.write()
    logger.info(
        "SWEEP_STARTED | sweep_id=%s | expected_runs=%d | workers=%d | spec=%s",
        sweep_id,
        len(entries),
        args.workers,
        args.sweep,
    )
    stop = threading.Event()
    poller = threading.Thread(
        target=poll_progress, args=(coordinator, stop), daemon=True
    )
    poller.start()
    try:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [
                pool.submit(run_candidate, coordinator, index, path, args.python)
                for index, path in enumerate(config_paths)
            ]
            for future in futures:
                future.result()
    except Exception as exc:
        stop.set()
        with coordinator.lock:
            status.update(
                status="FAILED",
                completed_at=utc_now(),
                error={"type": type(exc).__name__, "message": str(exc)},
            )
            coordinator.write()
        logger.exception("SWEEP_FAILED | sweep_id=%s", sweep_id)
        raise
    stop.set()
    poller.join()

    summary = write_summary(coordinator)
    completed = sum(entry["status"] == "COMPLETED" for entry in status["runs"])
    with coordinator.lock:
        status.update(summary_path=summary, completed_at=utc_now())
        if completed == len(entries):
            status["status"] = "COMPLETED"
        elif completed:
            status["status"] = "PARTIAL"
        else:
            status.update(
                status="FAILED",
                error={"type": "AllRunsFailed", "message": "no candidate completed"},
            )
        coordinator.write()
    event = {
        "COMPLETED": "SWEEP_COMPLETED",
        "PARTIAL": "SWEEP_PARTIAL",
        "FAILED": "SWEEP_FAILED",
    }[status["status"]]
    logger.info(
        "%s | sweep_id=%s | completed=%d/%d | summary=%s | selected=%s",
        event,
        sweep_id,
        completed,
        len(entries),
        summary,
        [],
    )
    return 0 if status["status"] == "COMPLETED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
