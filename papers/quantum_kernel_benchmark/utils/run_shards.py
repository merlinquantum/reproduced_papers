"""Sweep coordinator: run one configuration as parallel worker processes.

A configuration of this paper lists many independent hyperparameter studies.
This script runs them as separate ``implementation.py`` processes and keeps a
pool of ``--workers`` processes busy. It works on a laptop and inside one Slurm
job on a many-core node. Two modes:

* **Shard mode** (default): the studies are split into ``--shard-count``
  shards (study ``i`` of the eligible list goes to shard ``i mod
  shard_count``); each shard is one worker run.
* **Queue mode** (``--claims-dir``): every worker walks the whole eligible list
  in ``--study-order`` and takes a study only after creating its claim file
  (``lib/work_sharing.py``). Several jobs that share the claims directory, for
  example a CPU job and a GPU job, then split the studies between them without
  repeating any.

In both modes ``--min-features`` / ``--max-features`` restrict the studies to a
range of dataset widths (= qubits in E1/E2), and ``--skip-studies-in`` skips
studies finished in earlier sweep directories of the same configuration.

Artifacts under ``--sweep-dir`` (experiment-logging contract):

``sweep.log``, ``sweep_status.json``
    Written only by this coordinator.
``shard_<index>/run_*/`` or ``worker_<index>/run_*/``
    One run directory per shard or queue worker, written by the worker.
``results.csv``, ``summary.json``
    Merged study rows of this sweep and their coverage check, written at the
    end. In queue mode a study can also be covered by another job; the summary
    counts those separately, and ``utils/sweep_coverage.py`` checks the union of
    all sweep directories.

Example::

    python papers/quantum_kernel_benchmark/utils/run_shards.py \\
        --config configs/performance_grid_reduced.json \\
        --sweep-dir papers/quantum_kernel_benchmark/outdir/sweep_reduced \\
        --shard-count 12 --workers 6
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import subprocess
import sys
import time
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = PROJECT_DIR.parents[1]
for path in (REPO_ROOT, PROJECT_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import pandas as pd  # noqa: E402
from lib.experiment_logging import (  # noqa: E402
    configure_logging,
    git_state,
    sweep_progress,
    utc_now,
    write_json,
)
from lib.runner import planned_study_indices  # noqa: E402
from lib.work_sharing import (  # noqa: E402
    STUDY_ORDERS,
    claim_path,
    collect_finished_rows,
    done_path,
    read_claim,
)

from runtime_lib.config import deep_update, load_config  # noqa: E402

logger = logging.getLogger("sweep")
SWEEP_SCHEMA_VERSION = 1
POLL_SECONDS = 20.0
THREAD_VARIABLES = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
# glibc serves allocations above its mmap threshold (at most 32 MiB on 64-bit
# Linux) with a fresh mmap and unmaps them on free. A batch of 240 states is
# 63 MiB at 14 qubits and 126 MiB at 15, so every gate's temporaries were
# page-faulted and zero-filled again. Measured on a Linux cluster node (one
# thread, 240 states, 4 layers, YZ_CX / HZY_CZ / HighDim): ``simulate`` at 15
# qubits took 2.3-3.8x longer than with mmap disabled, and going from 14 to 15
# qubits cost 3.2-4.0x instead of 2.1-2.3x. With mmap off and no heap trimming
# freed blocks stay in the heap and are reused (peak RSS 2.4 GB instead of
# 1.9 GB). Arithmetic is unchanged. Other C libraries ignore these variables.
GLIBC_ALLOCATOR_VARIABLES = {
    "MALLOC_MMAP_MAX_": "0",
    "MALLOC_TRIM_THRESHOLD_": str(64 * 2**30),
}


def worker_environment(base: dict[str, str], threads_per_worker: int) -> dict[str, str]:
    """Return the environment of one worker process.

    Parameters
    ----------
    base : dict
        Environment of the coordinator.
    threads_per_worker : int
        Thread count for OpenMP, MKL and OpenBLAS.

    Returns
    -------
    dict
        Copy of ``base`` with the thread counts set and the glibc allocator
        settings of ``GLIBC_ALLOCATOR_VARIABLES`` added unless ``base``
        already sets them.
    """
    environment = dict(base)
    for variable in THREAD_VARIABLES:
        environment[variable] = str(threads_per_worker)
    for variable, value in GLIBC_ALLOCATOR_VARIABLES.items():
        environment.setdefault(variable, value)
    return environment


def parse_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the coordinator's command line."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--config", required=True, help="Config path relative to the paper folder"
    )
    parser.add_argument(
        "--sweep-dir", required=True, type=Path, help="Output directory of the sweep"
    )
    parser.add_argument(
        "--shard-count",
        type=int,
        default=None,
        help="Number of shards (shard mode; not allowed with --claims-dir)",
    )
    parser.add_argument(
        "--workers", required=True, type=int, help="Worker processes at the same time"
    )
    parser.add_argument(
        "--threads-per-worker",
        type=int,
        default=1,
        help="CPU threads each worker may use. Default value is 1.",
    )
    parser.add_argument(
        "--devices",
        nargs="+",
        default=["cpu"],
        help="Devices assigned to runs round-robin, e.g. cuda:0 cuda:1. "
        "Default value is cpu.",
    )
    parser.add_argument(
        "--seed-offset", type=int, default=0, help="Passed to every run. Default 0."
    )
    parser.add_argument(
        "--n-trials",
        type=int,
        default=None,
        help="Override hpo.n_trials. Default None.",
    )
    parser.add_argument(
        "--shards",
        type=int,
        nargs="+",
        default=None,
        help="Shard mode only: run only these shard indices. Default value is None "
        "(all shards).",
    )
    parser.add_argument(
        "--min-features",
        type=int,
        default=None,
        help="Only studies whose dataset has at least this many features. "
        "Default value is None.",
    )
    parser.add_argument(
        "--max-features",
        type=int,
        default=None,
        help="Only studies whose dataset has at most this many features. "
        "Default value is None.",
    )
    parser.add_argument(
        "--study-order",
        choices=STUDY_ORDERS,
        default="index",
        help="Order in which each run works through its studies. Default index.",
    )
    parser.add_argument(
        "--claims-dir",
        type=Path,
        default=None,
        help="Shared claims directory; switches to queue mode. Default None.",
    )
    parser.add_argument(
        "--skip-studies-in",
        type=Path,
        nargs="+",
        default=[],
        help="Earlier sweep directories of the same configuration whose finished "
        "studies are skipped. Default value is none.",
    )
    args = parser.parse_args(argv)
    if args.claims_dir is None and args.shard_count is None:
        parser.error("--shard-count is required without --claims-dir.")
    if args.claims_dir is not None and (
        args.shard_count is not None or args.shards is not None
    ):
        parser.error("--shard-count and --shards cannot be combined with --claims-dir.")
    return args


def shard_study_count(total_studies: int, shard_count: int, shard_index: int) -> int:
    """Return how many studies ``i mod shard_count == shard_index`` selects."""
    return len(range(shard_index, total_studies, shard_count))


def _relative(path: Path, sweep_dir: Path) -> str:
    return os.path.relpath(path, sweep_dir).replace(os.sep, "/")


def _latest_run_dir(run_root: Path) -> Path | None:
    candidates = sorted(run_root.glob("run_*"))
    return candidates[-1] if candidates else None


def _refresh_entry(entry: dict, run_root: Path, sweep_dir: Path) -> None:
    """Update a run entry's artifact paths and progress from disk."""
    run_dir = _latest_run_dir(run_root)
    if run_dir is None:
        return
    entry["run_id"] = run_dir.name
    entry["run_dir"] = _relative(run_dir, sweep_dir)
    entry["run_log"] = _relative(run_dir / "run.log", sweep_dir)
    entry["run_status"] = _relative(run_dir / "run_status.json", sweep_dir)
    entry["config_path"] = _relative(run_dir / "config_snapshot.json", sweep_dir)
    entry["metrics_path"] = _relative(run_dir / "metrics.json", sweep_dir)
    worker_status_path = run_dir / "run_status.json"
    if worker_status_path.exists():
        # The validator requires these fields to equal the worker's own record.
        worker_status = json.loads(worker_status_path.read_text(encoding="utf-8"))
        for key in ("candidate", "seed", "repetition"):
            entry[key] = worker_status[key]
    results = run_dir / "results.jsonl"
    if results.exists():
        with results.open("r", encoding="utf-8") as handle:
            entry["progress"]["current"] = sum(1 for _ in handle)


def _run_root(sweep_dir: Path, entry: dict) -> Path:
    return sweep_dir / entry["label"]


def _worker_command(args: argparse.Namespace, entry: dict, run_root: Path) -> list[str]:
    queue_mode = args.claims_dir is not None
    command = [
        sys.executable,
        str(REPO_ROOT / "implementation.py"),
        "--paper",
        PROJECT_DIR.name,
        "--config",
        args.config,
        "--shard-count",
        "1" if queue_mode else str(args.shard_count),
        "--shard-index",
        "0" if queue_mode else str(entry["shard_index"]),
        "--seed-offset",
        str(args.seed_offset),
        "--outdir",
        str(run_root),
        "--device",
        entry["device"],
        "--study-order",
        args.study_order,
    ]
    if args.n_trials is not None:
        command += ["--n-trials", str(args.n_trials)]
    if args.min_features is not None:
        command += ["--min-features", str(args.min_features)]
    if args.max_features is not None:
        command += ["--max-features", str(args.max_features)]
    if queue_mode:
        command += ["--claims-dir", str(args.claims_dir.resolve())]
    if args.skip_studies_in:
        command += ["--skip-studies-in"] + [
            str(p.resolve()) for p in args.skip_studies_in
        ]
    return command


def _run_status(entry: dict, sweep_dir: Path) -> str | None:
    """Return the worker's own terminal status, or None if unreadable."""
    if not entry["run_status"]:
        return None
    path = sweep_dir / entry["run_status"]
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8")).get("status")


def finished_elsewhere_indices(skip_dirs: list[Path], sweep_id: str) -> set[int]:
    """Return the study indices finished in earlier sweeps of the same config.

    Raises
    ------
    ValueError
        If a skipped sweep ran a different configuration, so that its study
        indices would not refer to the same studies.
    """
    indices = set()
    for skip_dir in skip_dirs:
        for snapshot in list(
            skip_dir.glob("shard_*/run_*/config_snapshot.json")
        ) + list(skip_dir.glob("worker_*/run_*/config_snapshot.json")):
            other = json.loads(snapshot.read_text(encoding="utf-8"))["experiment"]
            if other.get("sweep_id") != sweep_id:
                raise ValueError(
                    f"{snapshot} belongs to sweep '{other.get('sweep_id')}', "
                    f"not '{sweep_id}'."
                )
        indices |= {
            int(row["study_index"]) for row in collect_finished_rows([skip_dir])
        }
    return indices


def merge_results(
    sweep_dir: Path,
    planned_indices: list[int],
    finished_elsewhere: set[int],
    claims_dir: Path | None,
) -> dict:
    """Merge the study rows of all runs of this sweep and check coverage.

    Parameters
    ----------
    sweep_dir : pathlib.Path
        Sweep directory.
    planned_indices : list of int
        Study indices the launched runs are responsible for.
    finished_elsewhere : set of int
        Study indices finished in the ``--skip-studies-in`` sweeps.
    claims_dir : pathlib.Path or None
        Shared claims directory in queue mode.

    Returns
    -------
    dict
        Coverage summary. ``missing_study_indices`` lists planned studies that
        no sweep has finished or claimed; studies another job finished or still
        holds are counted separately.
    """
    rows = collect_finished_rows([sweep_dir])
    planned = set(planned_indices)
    summary = {
        "planned_studies": len(planned),
        "observed_studies": 0,
        "finished_elsewhere_studies": len(planned & finished_elsewhere),
        "done_by_other_jobs": 0,
        "claimed_by_other_jobs_unfinished": [],
        "missing_study_indices": [],
        "duplicated_study_indices": [],
        "non_finite_primary_metric": 0,
        "results_path": None,
    }
    observed: list[int] = []
    if rows:
        table = pd.DataFrame(rows).drop(columns="_source").sort_values("study_index")
        table.to_csv(sweep_dir / "results.csv", index=False)
        observed = table["study_index"].astype(int).tolist()
        primary = table["mse_test"].where(
            table["task"] == "regression", table.get("roc_auc_test")
        )
        summary.update(
            observed_studies=len(set(observed)),
            duplicated_study_indices=sorted(
                {i for i in observed if observed.count(i) > 1}
            ),
            non_finite_primary_metric=int((~pd.Series(primary).apply(pd.notna)).sum()),
            results_path="results.csv",
        )
    leftover = sorted(planned - set(observed) - finished_elsewhere)
    missing = []
    for index in leftover:
        if claims_dir is not None and done_path(claims_dir, index).exists():
            summary["done_by_other_jobs"] += 1
        elif claims_dir is not None and claim_path(claims_dir, index).exists():
            holder = read_claim(claim_path(claims_dir, index))
            summary["claimed_by_other_jobs_unfinished"].append(
                {"study_index": index, "job_id": holder.get("job_id")}
            )
        else:
            missing.append(index)
    summary["missing_study_indices"] = missing
    return summary


def _plan_runs(
    args: argparse.Namespace, eligible: list[int], remaining: int
) -> list[dict]:
    """Return the run entries of the sweep status (one per shard or worker)."""
    if args.claims_dir is not None:
        # Each queue worker is expected to finish about an equal part of the
        # studies that are not finished yet; the total only feeds the progress line.
        share = math.ceil(remaining / args.workers) if remaining else 0
        return [
            {
                "label": f"worker_{k:04d}",
                "shard_index": k,
                "planned": None,
                "total": share,
            }
            for k in range(args.workers)
        ]
    shard_indices = (
        list(range(args.shard_count)) if args.shards is None else list(args.shards)
    )
    return [
        {
            "label": f"shard_{index:04d}",
            "shard_index": index,
            "planned": eligible[index :: args.shard_count],
            "total": shard_study_count(len(eligible), args.shard_count, index),
        }
        for index in shard_indices
    ]


def main(argv: list[str] | None = None) -> int:
    """Run the sweep; return 0 when every run completed and coverage holds."""
    args = parse_arguments(argv)
    sweep_dir = args.sweep_dir.resolve()
    sweep_dir.mkdir(parents=True, exist_ok=True)
    configure_logging(sweep_dir / "sweep.log")

    cfg = deep_update(
        load_config(PROJECT_DIR / "configs" / "defaults.json"),
        load_config(PROJECT_DIR / args.config),
    )
    cfg["work_sharing"].update(
        min_features=args.min_features, max_features=args.max_features
    )
    eligible = planned_study_indices(cfg)
    sweep_id = cfg["experiment"]["sweep_id"]
    if not sweep_id:
        raise ValueError("The config must set experiment.sweep_id for a sweep.")
    status_path = sweep_dir / "sweep_status.json"
    if status_path.exists():
        raise FileExistsError(f"{status_path} exists; use a new --sweep-dir.")
    skip_dirs = [path.resolve() for path in args.skip_studies_in]
    finished_elsewhere = finished_elsewhere_indices(skip_dirs, sweep_id)
    plan = _plan_runs(args, eligible, len(set(eligible) - finished_elsewhere))
    planned_indices = (
        eligible
        if args.claims_dir is not None
        else sorted(i for entry in plan for i in entry["planned"])
    )
    pending = list(range(len(plan)))
    status = {
        "schema_version": SWEEP_SCHEMA_VERSION,
        "sweep_id": sweep_id,
        "status": "RUNNING",
        "started_at": utc_now(),
        "completed_at": None,
        "code": git_state(REPO_ROOT),
        "expected_runs": len(plan),
        "runs": [
            {
                "run_id": None,
                "candidate": None,
                "seed": None,
                "repetition": args.seed_offset,
                "status": "PLANNED",
                "label": entry["label"],
                "shard_index": entry["shard_index"],
                "device": args.devices[entry["shard_index"] % len(args.devices)],
                "run_dir": None,
                "run_log": None,
                "run_status": None,
                "config_path": None,
                "metrics_path": None,
                "progress": {"current": 0, "total": entry["total"], "unit": "studies"},
            }
            for entry in plan
        ],
        "work_sharing": {
            "mode": "queue" if args.claims_dir is not None else "shard",
            "min_features": args.min_features,
            "max_features": args.max_features,
            "study_order": args.study_order,
            "claims_dir": str(args.claims_dir.resolve()) if args.claims_dir else None,
            "skip_studies_in": [str(p) for p in skip_dirs],
            "eligible_studies": len(eligible),
            "finished_elsewhere": len(set(eligible) & finished_elsewhere),
        },
        "summary_path": None,
        "selected_candidates": None,
        "error": None,
    }
    write_json(status_path, status)
    logger.info(
        "SWEEP_STARTED | sweep_id=%s | mode=%s | expected_runs=%d | planned_studies=%d | "
        "finished_elsewhere=%d | order=%s | features=%s..%s | workers=%d | devices=%s",
        sweep_id,
        status["work_sharing"]["mode"],
        len(plan),
        len(planned_indices),
        status["work_sharing"]["finished_elsewhere"],
        args.study_order,
        args.min_features,
        args.max_features,
        args.workers,
        args.devices,
    )

    environment = worker_environment(dict(os.environ), args.threads_per_worker)
    logger.info(
        "WORKER_ENVIRONMENT | threads=%d | %s",
        args.threads_per_worker,
        " | ".join(f"{name}={environment[name]}" for name in GLIBC_ALLOCATOR_VARIABLES),
    )
    # Workers copied to a machine without .git read the commit from here.
    environment.setdefault("ALPS_CODE_COMMIT", status["code"]["commit"])
    environment.setdefault("ALPS_CODE_DIRTY", "1" if status["code"]["dirty"] else "0")

    running: dict[int, subprocess.Popen] = {}
    last_logged_progress = None
    try:
        while pending or running:
            while pending and len(running) < args.workers:
                position = pending.pop(0)
                entry = status["runs"][position]
                run_root = _run_root(sweep_dir, entry)
                run_root.mkdir(parents=True, exist_ok=True)
                with (run_root / "worker_output.txt").open("w") as output:
                    running[position] = subprocess.Popen(
                        _worker_command(args, entry, run_root),
                        cwd=REPO_ROOT,
                        env=environment,
                        stdout=output,
                        stderr=subprocess.STDOUT,
                    )
                entry["status"] = "RUNNING"
                write_json(status_path, status)
                logger.info(
                    "CANDIDATE_STARTED | run_id=%s | device=%s",
                    entry["label"],
                    entry["device"],
                )
            time.sleep(POLL_SECONDS)
            for position, process in list(running.items()):
                entry = status["runs"][position]
                run_root = _run_root(sweep_dir, entry)
                # Read the exit state first so the final refresh sees all files.
                return_code = process.poll()
                _refresh_entry(entry, run_root, sweep_dir)
                if return_code is None:
                    continue
                del running[position]
                if return_code == 0 and _run_status(entry, sweep_dir) == "COMPLETED":
                    entry["status"] = "COMPLETED"
                    logger.info(
                        "CANDIDATE_COMPLETED | run_id=%s | metrics=%s",
                        entry["label"],
                        entry["metrics_path"],
                    )
                else:
                    entry["status"] = "FAILED"
                    logger.error(
                        "CANDIDATE_FAILED | run_id=%s | exit_code=%s | output=%s",
                        entry["label"],
                        return_code,
                        _relative(run_root / "worker_output.txt", sweep_dir),
                    )
            write_json(status_path, status)
            progress = sweep_progress(status)
            if progress != last_logged_progress:
                logger.info("SWEEP_PROGRESS | %s", progress)
                last_logged_progress = progress

        summary = merge_results(
            sweep_dir,
            planned_indices,
            finished_elsewhere,
            args.claims_dir.resolve() if args.claims_dir else None,
        )
        write_json(sweep_dir / "summary.json", summary)
        status["summary_path"] = "summary.json"
        failed = [r for r in status["runs"] if r["status"] != "COMPLETED"]
        complete = not failed and not summary["missing_study_indices"]
        complete = complete and not summary["duplicated_study_indices"]
        status.update(
            status="COMPLETED" if complete else "PARTIAL", completed_at=utc_now()
        )
        write_json(status_path, status)
        if summary["claimed_by_other_jobs_unfinished"]:
            logger.warning(
                "STUDIES_HELD_BY_OTHER_JOBS | unfinished=%d | check them with "
                "utils/sweep_coverage.py once those jobs end",
                len(summary["claimed_by_other_jobs_unfinished"]),
            )
        if complete:
            logger.info(
                "SWEEP_COMPLETED | summary=summary.json | selected=None | studies=%d | "
                "finished_elsewhere=%d | done_by_other_jobs=%d",
                summary["observed_studies"],
                summary["finished_elsewhere_studies"],
                summary["done_by_other_jobs"],
            )
        else:
            logger.warning(
                "SWEEP_PARTIAL | summary=summary.json | failed_runs=%d | "
                "missing_studies=%d | duplicated_studies=%d",
                len(failed),
                len(summary["missing_study_indices"]),
                len(summary["duplicated_study_indices"]),
            )
        return 0 if complete else 1
    except BaseException as error:
        for process in running.values():
            process.terminate()
        status.update(
            status="FAILED",
            completed_at=utc_now(),
            error={"type": type(error).__name__, "message": str(error)},
        )
        write_json(status_path, status)
        logger.exception("SWEEP_FAILED | sweep_id=%s", sweep_id)
        raise


if __name__ == "__main__":
    raise SystemExit(main())
