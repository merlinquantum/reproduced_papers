"""Sweep coordinator: run every planned candidate x seed as its own process.

Usage (from the repository root)::

    python papers/cayley_unitary_adapters_llm/utils/run_sweep.py \
        --spec papers/cayley_unitary_adapters_llm/configs/sweeps/<name>.json \
        --sweep-dir papers/cayley_unitary_adapters_llm/outdir/sweep_<name> \
        --device cuda:0

The spec (JSON) lists ``candidates``; each has a ``name``, a ``config`` (path
relative to the paper folder), optional ``overrides`` (extra CLI tokens) and
``seeds``. Runs execute sequentially (one GPU), each through the shared
runtime with ``--outdir <sweep_dir>`` so its ``run_*`` folder lands inside
the sweep directory. Only this coordinator writes ``sweep.log`` and
``sweep_status.json`` (logging contract); each run keeps its own ``run.log``.
A planned run gets at most two attempts in total; the coordinator never
retries automatically.

The summary table is produced separately by ``utils/summarize_sweep.py`` from
the runs' ``metrics.json`` files, using the selection rule declared in the
spec.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import subprocess
import sys
from pathlib import Path

PAPER_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = PAPER_DIR.parent.parent
sys.path[:0] = [str(PAPER_DIR.parent), str(REPO_ROOT)]

from cayley_unitary_adapters_llm.lib.experiment_logging import (  # noqa: E402
    configure_logging,
    git_state,
    sweep_progress,
    utc_now,
    write_json,
)
from cayley_unitary_adapters_llm.utils.summarize_sweep import summarize  # noqa: E402

logger = logging.getLogger("sweep")


def _planned_runs(spec: dict) -> list[dict]:
    runs = []
    for candidate in spec["candidates"]:
        for repetition, seed in enumerate(candidate["seeds"]):
            runs.append(
                {
                    "run_id": None,
                    "candidate": candidate["name"],
                    "seed": int(seed),
                    "repetition": repetition,
                    "status": "PLANNED",
                    "run_dir": None,
                    "run_log": None,
                    "run_status": None,
                    "config_path": None,
                    "metrics_path": None,
                    "command": None,
                }
            )
    return runs


def _new_run_dir(sweep_dir: Path, before: set[str]) -> Path | None:
    created = sorted(
        p for p in sweep_dir.glob("run_*") if p.is_dir() and p.name not in before
    )
    return created[-1] if created else None


def _relative(path: Path, sweep_dir: Path) -> str:
    return os.path.relpath(path, sweep_dir)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--spec", required=True, type=Path)
    parser.add_argument("--sweep-dir", required=True, type=Path)
    parser.add_argument("--device", required=True)
    parser.add_argument(
        "--only",
        nargs="*",
        default=None,
        help="Run only these candidate names (others stay PLANNED)",
    )
    args = parser.parse_args(argv)

    spec_text = args.spec.read_text(encoding="utf-8")
    spec = json.loads(spec_text)
    sweep_dir = args.sweep_dir.resolve()
    sweep_dir.mkdir(parents=True, exist_ok=True)
    # The sweep keeps its own copy of the spec: a remote launch runs from a
    # temporary code copy that is deleted after the results are fetched.
    (sweep_dir / "spec.json").write_text(spec_text, encoding="utf-8")
    configure_logging(sweep_dir / "sweep.log")
    status_path = sweep_dir / "sweep_status.json"
    runs = _planned_runs(spec)
    status = {
        "schema_version": 1,
        "sweep_id": spec["sweep_id"],
        "status": "RUNNING",
        "started_at": utc_now(),
        "completed_at": None,
        "code": git_state(PAPER_DIR),
        "expected_runs": len(runs),
        "runs": runs,
        "summary_path": None,
        "selected_candidates": [],
        "selection_rule": spec["selection"],
        "spec_path": "spec.json",
        "error": None,
    }
    write_json(status_path, status)
    logger.info(
        "SWEEP_STARTED | sweep_id=%s | expected_runs=%d | device=%s",
        spec["sweep_id"],
        len(runs),
        args.device,
    )

    environment = dict(os.environ, ALPS_SWEEP_ID=spec["sweep_id"])
    candidates = {c["name"]: c for c in spec["candidates"]}
    try:
        for entry in runs:
            if args.only is not None and entry["candidate"] not in args.only:
                continue
            candidate = candidates[entry["candidate"]]
            command = [
                sys.executable,
                str(REPO_ROOT / "implementation.py"),
                "--paper",
                "cayley_unitary_adapters_llm",
                "--config",
                candidate["config"],
                "--seed",
                str(entry["seed"]),
                "--device",
                args.device,
                "--outdir",
                str(sweep_dir),
                *candidate.get("overrides", []),
            ]
            entry["command"] = " ".join(command[1:])
            entry["status"] = "RUNNING"
            write_json(status_path, status)
            logger.info(
                "CANDIDATE_STARTED | candidate=%s | seed=%d | command=%s",
                entry["candidate"],
                entry["seed"],
                entry["command"],
            )
            before = {p.name for p in sweep_dir.glob("run_*")}
            run_environment = dict(
                environment,
                ALPS_SWEEP_CANDIDATE=entry["candidate"],
                ALPS_SWEEP_REPETITION=str(entry["repetition"]),
            )
            completed = subprocess.run(command, cwd=REPO_ROOT, env=run_environment)
            run_dir = _new_run_dir(sweep_dir, before)
            if run_dir is not None:
                entry.update(
                    run_id=run_dir.name,
                    run_dir=_relative(run_dir, sweep_dir),
                    run_log=_relative(run_dir / "run.log", sweep_dir),
                    run_status=_relative(run_dir / "run_status.json", sweep_dir),
                    config_path=_relative(run_dir / "config_snapshot.json", sweep_dir),
                )
            run_state = None
            if run_dir is not None and (run_dir / "run_status.json").exists():
                run_state = json.loads((run_dir / "run_status.json").read_text())
            if (
                completed.returncode == 0
                and run_state is not None
                and run_state.get("status") == "COMPLETED"
                and (run_dir / "metrics.json").exists()
            ):
                entry["status"] = "COMPLETED"
                entry["metrics_path"] = _relative(run_dir / "metrics.json", sweep_dir)
                logger.info(
                    "CANDIDATE_COMPLETED | candidate=%s | seed=%d | run_id=%s | metrics=%s",
                    entry["candidate"],
                    entry["seed"],
                    entry["run_id"],
                    entry["metrics_path"],
                )
            else:
                entry["status"] = "FAILED"
                logger.info(
                    "CANDIDATE_FAILED | candidate=%s | seed=%d | run_id=%s | exit=%d",
                    entry["candidate"],
                    entry["seed"],
                    entry["run_id"],
                    completed.returncode,
                )
            write_json(status_path, status)
            logger.info("SWEEP_PROGRESS | %s", sweep_progress(status))

        n_completed = sum(r["status"] == "COMPLETED" for r in runs)
        summary_path, selected, complete = summarize(sweep_dir)
        status.update(
            completed_at=utc_now(),
            summary_path=_relative(summary_path, sweep_dir),
            selected_candidates=selected,
        )
        if n_completed == len(runs) and complete:
            status["status"] = "COMPLETED"
            write_json(status_path, status)
            logger.info(
                "SWEEP_COMPLETED | completed=%d/%d | summary=%s | selected=%s",
                n_completed,
                len(runs),
                status["summary_path"],
                ",".join(selected),
            )
        else:
            status["status"] = "PARTIAL"
            write_json(status_path, status)
            logger.info(
                "SWEEP_PARTIAL | completed=%d/%d | summary=%s",
                n_completed,
                len(runs),
                status["summary_path"],
            )
        return 0 if n_completed == len(runs) else 1
    except Exception as exc:
        status.update(
            status="FAILED",
            completed_at=utc_now(),
            error={"type": type(exc).__name__, "message": str(exc)},
        )
        write_json(status_path, status)
        logger.exception("SWEEP_FAILED | sweep_id=%s", spec["sweep_id"])
        raise


if __name__ == "__main__":
    raise SystemExit(main())
