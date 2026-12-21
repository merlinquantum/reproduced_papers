"""Sweep coordinator: run one config for several seeds in parallel.

Each seed is one independent run of the shared runtime with its own
``run.log``. The coordinator alone writes ``sweep.log`` and
``sweep_status.json`` in the sweep directory, and ``sweep_summary.json`` for
imputation configs. No candidate is selected: a sweep here is a set of
repetitions of one configuration.

Example (from the repository root)::

    python papers/QNN_clinical_imputation/utils/run_seeds.py \
        --config configs/hybrid_16q_original.json --seeds 0-9 --workers 10 \
        --sweep-dir outdir/sweep_hybrid_16q_original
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

PAPER_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = PAPER_DIR.parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(PAPER_DIR))

from lib.experiment_logging import (  # noqa: E402
    configure_logging,
    git_state,
    sweep_progress,
    utc_now,
    write_json,
)
from utils.aggregate import summarize_runs  # noqa: E402

logger = logging.getLogger("run_seeds")


def parse_seeds(text: str) -> list[int]:
    """Parse ``"0-9"`` or ``"0,3,7"`` into a list of seeds."""
    seeds: list[int] = []
    for part in text.split(","):
        if "-" in part:
            first, last = part.split("-")
            seeds.extend(range(int(first), int(last) + 1))
        else:
            seeds.append(int(part))
    if len(set(seeds)) != len(seeds):
        raise ValueError(f"duplicate seeds in {text!r}")
    return seeds


def _run_one(
    seed: int,
    config: str,
    seed_outdir: Path,
    threads: int,
    device: str,
    sweep_id: str,
    data_root: Path,
) -> int:
    """Run one seed as a subprocess and return its exit code."""
    environment = dict(os.environ)
    for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        environment[variable] = str(threads)
    command = [
        sys.executable,
        str(REPO_ROOT / "implementation.py"),
        "--paper",
        PAPER_DIR.name,
        "--config",
        config,
        "--seed",
        str(seed),
        "--device",
        device,
        "--outdir",
        str(seed_outdir),
        "--sweep-id",
        sweep_id,
        "--run-id",
        f"seed_{seed}",
        # Always explicit: the shared runtime changes into the paper folder,
        # where its repository-root detection would pick `<paper>/data`.
        "--data-root",
        str(data_root),
    ]
    with (seed_outdir / "process_output.txt").open("w", encoding="utf-8") as output:
        return subprocess.call(
            command, cwd=REPO_ROOT, env=environment, stdout=output, stderr=output
        )


def _entry(seed: int, sweep_dir: Path) -> dict:
    """Initial sweep-status entry of one seed."""
    return {
        "run_id": f"seed_{seed}",
        "candidate": {"seed": seed},
        "seed": seed,
        "repetition": 0,
        "status": "PLANNED",
        "run_dir": None,
        "run_log": None,
        "run_status": None,
        "config_path": None,
        "metrics_path": None,
    }


def _locate_run(entry: dict, seed_outdir: Path, sweep_dir: Path) -> Path | None:
    """Fill the artifact paths of a finished seed; return its run directory."""
    run_dirs = sorted(seed_outdir.glob("run_*"))
    if len(run_dirs) != 1:
        return None
    relative = run_dirs[0].relative_to(sweep_dir).as_posix()
    entry.update(
        run_dir=relative,
        run_log=f"{relative}/run.log",
        run_status=f"{relative}/run_status.json",
        config_path=f"{relative}/config_snapshot.json",
        metrics_path=f"{relative}/metrics.json",
    )
    return run_dirs[0]


def main() -> int:
    """Run the sweep; exit code 0 only if every seed completed."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", required=True, help="config path relative to the paper folder"
    )
    parser.add_argument("--seeds", required=True, help="e.g. 0-9 or 0,1,2")
    parser.add_argument(
        "--workers", type=int, required=True, help="seeds run in parallel"
    )
    parser.add_argument(
        "--threads-per-run", type=int, default=1, help="BLAS/OpenMP threads per seed"
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--data-root",
        type=Path,
        default=REPO_ROOT / "data",
        help="shared data root; default is <repository>/data",
    )
    parser.add_argument(
        "--sweep-dir", required=True, type=Path, help="relative to the paper folder"
    )
    args = parser.parse_args()

    seeds = parse_seeds(args.seeds)
    sweep_dir = (
        args.sweep_dir if args.sweep_dir.is_absolute() else PAPER_DIR / args.sweep_dir
    )
    sweep_dir.mkdir(parents=True, exist_ok=False)
    configure_logging(sweep_dir / "sweep.log")
    status = {
        "schema_version": 1,
        "sweep_id": sweep_dir.name,
        "status": "RUNNING",
        "started_at": utc_now(),
        "completed_at": None,
        "code": git_state(REPO_ROOT),
        "expected_runs": len(seeds),
        "runs": [_entry(seed, sweep_dir) for seed in seeds],
        "summary_path": None,
        "selected_candidates": [],
        "error": None,
        "config": args.config,
    }
    entries = {entry["seed"]: entry for entry in status["runs"]}
    status_path = sweep_dir / "sweep_status.json"
    write_json(status_path, status)
    logger.info(
        "SWEEP_STARTED | sweep_id=%s | config=%s | expected_runs=%d | workers=%d",
        status["sweep_id"],
        args.config,
        len(seeds),
        args.workers,
    )

    completed_dirs: list[Path] = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        pending = {}
        for seed in seeds:
            seed_outdir = sweep_dir / f"seed_{seed}"
            seed_outdir.mkdir()
            future = pool.submit(
                _run_one,
                seed,
                args.config,
                seed_outdir,
                args.threads_per_run,
                args.device,
                sweep_dir.name,
                args.data_root.resolve(),
            )
            pending[future] = (seed, seed_outdir)
            entries[seed]["status"] = "RUNNING"
            logger.info(
                "CANDIDATE_STARTED | run_id=seed_%d | candidate=seed %d", seed, seed
            )
        write_json(status_path, status)
        while pending:
            finished, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in finished:
                seed, seed_outdir = pending.pop(future)
                entry = entries[seed]
                run_dir = _locate_run(entry, seed_outdir, sweep_dir)
                run_status = None
                if run_dir is not None and (run_dir / "run_status.json").is_file():
                    run_status = json.loads(
                        (run_dir / "run_status.json").read_text(encoding="utf-8")
                    )
                    # The run records its own candidate description.
                    entry["candidate"] = run_status["candidate"]
                if (
                    future.result() == 0
                    and run_status
                    and run_status["status"] == "COMPLETED"
                ):
                    entry["status"] = "COMPLETED"
                    completed_dirs.append(run_dir)
                    logger.info(
                        "CANDIDATE_COMPLETED | run_id=seed_%d | metrics=%s",
                        seed,
                        entry["metrics_path"],
                    )
                else:
                    entry["status"] = "FAILED"
                    logger.error(
                        "CANDIDATE_FAILED | run_id=seed_%d | exit_code=%s | output=%s",
                        seed,
                        future.result(),
                        (seed_outdir / "process_output.txt")
                        .relative_to(sweep_dir)
                        .as_posix(),
                    )
                write_json(status_path, status)
                logger.info("SWEEP_PROGRESS | %s", sweep_progress(status))

    if completed_dirs:
        first_metrics = json.loads(
            (completed_dirs[0] / "metrics.json").read_text(encoding="utf-8")
        )
        if first_metrics["experiment"] == "imputation":
            write_json(sweep_dir / "sweep_summary.json", summarize_runs(completed_dirs))
            status["summary_path"] = "sweep_summary.json"
    n_completed = len(completed_dirs)
    status["completed_at"] = utc_now()
    if n_completed == len(seeds):
        status["status"] = "COMPLETED"
        write_json(status_path, status)
        logger.info(
            "SWEEP_COMPLETED | summary=%s | selected=none", status["summary_path"]
        )
        return 0
    status["status"] = "PARTIAL" if n_completed else "FAILED"
    status["error"] = {
        "type": "IncompleteSweep",
        "message": f"{n_completed} of {len(seeds)} seeds completed",
    }
    write_json(status_path, status)
    logger.error(
        "SWEEP_%s | completed=%d/%d", status["status"], n_completed, len(seeds)
    )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
