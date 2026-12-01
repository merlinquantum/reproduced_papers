"""Launch one planned sweep of shared-runtime runs in parallel and log it.

Usage (from the repository root or the paper folder)::

    python papers/multiphoton_qml_scaling/utils/run_sweep.py \
        papers/multiphoton_qml_scaling/utils/sweeps/<sweep>.json [--workers 8]

A sweep spec (JSON) fixes, before launch:

* ``sweep_id``, ``purpose`` and ``base_config`` (a paper config, relative to the
  paper folder);
* ``candidates``: either a list of override dicts or ``{"grid": {path: values}}``;
  keys are dotted config paths (``model.n_photons``);
* ``repetitions``: ``{path: values}``; the full product is run for every candidate;
  ``seed`` is the run's global seed when it is a repetition key, else ``fixed_seed``;
* ``constant``: optional ``{path: value}`` applied to every run of the sweep;
* ``linked``: optional ``{target_path: source_path}`` copies (e.g. the SPSA seed
  follows the initialization seed);
* ``selection``: metric, direction, split, checkpoint, aggregation, tie tolerance
  and rule, recorded verbatim in the sweep plan.

Each planned run is one ``implementation.py`` process with its own overlay config
and its own ``--outdir`` (``<sweep_dir>/runs/<run_key>/``), so parallel runs never
share a run directory or a log handler. The coordinator alone writes
``sweep.log``, ``sweep_status.json`` and ``sweep_plan.json``; at the end it calls
``utils/summarize_sweep.py`` and records the summary path.

Every planned run gets one attempt here. A failed run stays ``FAILED`` and the
sweep ends ``PARTIAL``; a second attempt is a deliberate relaunch after diagnosis.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import itertools
import json
import logging
import os
import subprocess
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

PAPER_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = next(p for p in PAPER_DIR.parents if (p / "runtime_lib").is_dir())
sys.path.insert(0, str(PAPER_DIR.parent))

from multiphoton_qml_scaling.lib.experiment_logging import (  # noqa: E402
    git_state,
    sweep_progress,
    utc_now,
    write_json,
)

SCHEMA_VERSION = 1
logger = logging.getLogger("sweep")


def set_path(config: dict, dotted: str, value) -> None:
    """Set ``config[a][b]... = value`` for ``dotted = "a.b..."``."""
    *parents, leaf = dotted.split(".")
    node = config
    for key in parents:
        node = node.setdefault(key, {})
    node[leaf] = value


def get_path(config: dict, dotted: str):
    """Read ``config[a][b]...`` for ``dotted = "a.b..."``."""
    node = config
    for key in dotted.split("."):
        node = node[key]
    return node


def expand(axes: dict) -> list[dict]:
    """Cartesian product of ``{path: values}`` as a list of ``{path: value}``."""
    keys = list(axes)
    return [dict(zip(keys, values)) for values in itertools.product(*axes.values())]


def label(assignment: dict) -> str:
    """Filesystem-safe key such as ``model.n_photons=2_training.threshold=0.9``."""
    return "_".join(f"{k.split('.')[-1]}={v}" for k, v in assignment.items()) or "base"


def code_fingerprint() -> str:
    """SHA-256 over the paper's ``lib/`` sources and configs.

    The paper folder is not committed yet, so the Git commit alone does not pin the
    code; this digest does.
    """
    digest = hashlib.sha256()
    for path in sorted(
        list((PAPER_DIR / "lib").glob("*.py"))
        + list((PAPER_DIR / "configs").glob("*.json"))
    ):
        digest.update(path.relative_to(PAPER_DIR).as_posix().encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def plan_runs(spec: dict) -> list[dict]:
    """Expand a sweep spec into the full candidate-by-repetition run list."""
    if "grid" in spec["candidates"]:
        candidates = expand(spec["candidates"]["grid"])
    else:
        candidates = list(spec["candidates"])
    repetitions = expand(spec["repetitions"])
    runs = []
    for candidate in candidates:
        for repetition in repetitions:
            seed = repetition.get("seed", spec.get("fixed_seed"))
            if seed is None:
                raise ValueError("spec needs a 'seed' repetition axis or 'fixed_seed'")
            runs.append(
                {
                    "run_key": f"{label(candidate)}__{label(repetition)}",
                    "candidate": candidate,
                    "repetition": label(repetition),
                    "repetition_values": repetition,
                    "seed": int(seed),
                }
            )
    keys = [run["run_key"] for run in runs]
    if len(set(keys)) != len(keys):
        raise ValueError("duplicate run keys in the sweep plan")
    return runs


def overlay_config(spec: dict, run: dict, sweep_id: str, run_outdir: Path) -> dict:
    """Base config plus the run's candidate, repetition, links and sweep identity."""
    base = json.loads((PAPER_DIR / spec["base_config"]).read_text())
    config = copy.deepcopy(base)
    for path, value in spec.get("constant", {}).items():
        set_path(config, path, value)
    for path, value in {**run["candidate"], **run["repetition_values"]}.items():
        set_path(config, path, value)
    for target, source in spec.get("linked", {}).items():
        merged = {**run["candidate"], **run["repetition_values"]}
        set_path(
            config,
            target,
            merged[source] if source in merged else get_path(config, source),
        )
    config["seed"] = run["seed"]
    config["outdir"] = str(run_outdir)
    config["sweep"] = {
        "sweep_id": sweep_id,
        "candidate": run["candidate"],
        "repetition": run["repetition"],
    }
    return config


class Coordinator:
    """Owns ``sweep_status.json`` and ``sweep.log``; workers only run processes."""

    def __init__(self, spec: dict, sweep_dir: Path, workers: int) -> None:
        self.spec = spec
        self.sweep_dir = sweep_dir
        self.workers = workers
        self.lock = threading.Lock()
        self.planned = plan_runs(spec)
        self.status = {
            "schema_version": SCHEMA_VERSION,
            "sweep_id": spec["sweep_id"],
            "status": "RUNNING",
            "started_at": utc_now(),
            "completed_at": None,
            "code": {**git_state(REPO_ROOT), "paper_code_sha256": code_fingerprint()},
            "expected_runs": len(self.planned),
            "runs": [
                {
                    "run_id": run["run_key"],
                    "candidate": run["candidate"],
                    "seed": run["seed"],
                    "repetition": run["repetition"],
                    "status": "PLANNED",
                    "attempt": 0,
                    "command": None,
                    "run_dir": None,
                    "run_log": None,
                    "run_status": None,
                    "config_path": None,
                    "metrics_path": None,
                }
                for run in self.planned
            ],
            "summary_path": None,
            "selected_candidates": [],
            "error": None,
        }

    def write_status(self) -> None:
        write_json(self.sweep_dir / "sweep_status.json", self.status)
        if self.status["status"] == "RUNNING":
            logger.info("SWEEP_PROGRESS | %s", sweep_progress(self.status))

    def execute(self, index: int) -> None:
        run = self.planned[index]
        entry = self.status["runs"][index]
        run_root = self.sweep_dir / "runs" / run["run_key"]
        run_root.mkdir(parents=True, exist_ok=False)
        overlay_path = run_root / "overlay_config.json"
        overlay_path.write_text(
            json.dumps(
                overlay_config(self.spec, run, self.spec["sweep_id"], run_root),
                indent=2,
            )
        )
        command = [
            sys.executable,
            "implementation.py",
            "--paper",
            "multiphoton_qml_scaling",
            "--config",
            str(overlay_path),
        ]
        with self.lock:
            entry.update(status="RUNNING", attempt=1, command=" ".join(command))
            logger.info(
                "CANDIDATE_STARTED | run_id=%s | candidate=%s | seed=%d",
                run["run_key"],
                json.dumps(run["candidate"]),
                run["seed"],
            )
            self.write_status()
        # One BLAS/OpenMP thread per worker so parallel runs do not oversubscribe cores.
        environment = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
        with open(run_root / "stdout.txt", "w") as stdout:
            completed = subprocess.run(
                command,
                cwd=REPO_ROOT,
                env=environment,
                stdout=stdout,
                stderr=subprocess.STDOUT,
            )
        run_dirs = sorted(run_root.glob("run_*"))
        outcome, reason = self._check(completed.returncode, run_dirs)
        with self.lock:
            if run_dirs:
                run_dir = run_dirs[-1]
                relative = os.path.relpath(run_dir, self.sweep_dir)
                entry.update(
                    run_id=run_dir.name,
                    run_dir=relative,
                    run_log=f"{relative}/run.log",
                    run_status=f"{relative}/run_status.json",
                    config_path=f"{relative}/config_snapshot.json",
                    metrics_path=f"{relative}/metrics.json",
                )
            entry["status"] = outcome
            if outcome == "COMPLETED":
                logger.info(
                    "CANDIDATE_COMPLETED | run_id=%s | metrics=%s",
                    entry["run_id"],
                    entry["metrics_path"],
                )
            else:
                entry["error"] = reason
                logger.error(
                    "CANDIDATE_FAILED | run_id=%s | reason=%s", entry["run_id"], reason
                )
            self.write_status()

    @staticmethod
    def _check(returncode: int, run_dirs: list[Path]) -> tuple[str, str | None]:
        """``COMPLETED`` needs exit 0, one run dir, a COMPLETED status and metrics."""
        if returncode != 0:
            return "FAILED", f"exit code {returncode}"
        if len(run_dirs) != 1:
            return "FAILED", f"expected one run directory, found {len(run_dirs)}"
        try:
            run_status = json.loads((run_dirs[0] / "run_status.json").read_text())
            json.loads((run_dirs[0] / "metrics.json").read_text())
        except (OSError, ValueError) as error:
            return "FAILED", f"unreadable artifacts: {error}"
        if run_status.get("status") != "COMPLETED":
            return "FAILED", f"run status {run_status.get('status')}"
        return "COMPLETED", None

    def run(self) -> int:
        write_json(
            self.sweep_dir / "sweep_plan.json",
            {
                "spec": self.spec,
                "planned_runs": [
                    {k: run[k] for k in ("run_key", "candidate", "repetition", "seed")}
                    for run in self.planned
                ],
                "code": self.status["code"],
                "workers": self.workers,
                "python": sys.executable,
                "thread_env": {"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"},
            },
        )
        logger.info(
            "SWEEP_STARTED | sweep_id=%s | expected_runs=%d | workers=%d | base_config=%s",
            self.spec["sweep_id"],
            len(self.planned),
            self.workers,
            self.spec["base_config"],
        )
        self.write_status()
        try:
            with ThreadPoolExecutor(max_workers=self.workers) as pool:
                list(pool.map(self.execute, range(len(self.planned))))
            summary_path = self.sweep_dir / "summary.json"
            subprocess.run(
                [
                    sys.executable,
                    str(PAPER_DIR / "utils" / "summarize_sweep.py"),
                    str(self.sweep_dir),
                ],
                check=True,
            )
        except Exception as error:  # record, log the traceback, end FAILED
            logger.error("SWEEP_FAILED | %s\n%s", error, traceback.format_exc())
            self.status.update(
                status="FAILED",
                completed_at=utc_now(),
                error={"type": type(error).__name__, "message": str(error)},
            )
            write_json(self.sweep_dir / "sweep_status.json", self.status)
            return 1
        completed = sum(run["status"] == "COMPLETED" for run in self.status["runs"])
        final = "COMPLETED" if completed == len(self.planned) else "PARTIAL"
        self.status.update(
            status=final,
            completed_at=utc_now(),
            summary_path=os.path.relpath(summary_path, self.sweep_dir),
        )
        write_json(self.sweep_dir / "sweep_status.json", self.status)
        logger.info(
            "SWEEP_%s | summary=%s | completed=%d/%d | selected=%s",
            final,
            self.status["summary_path"],
            completed,
            len(self.planned),
            self.status["selected_candidates"],
        )
        return 0 if final == "COMPLETED" else 2


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("spec", type=Path, help="sweep spec JSON")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args(argv)
    spec = json.loads(args.spec.read_text())
    timestamp = time.strftime("%Y%m%d-%H%M%S")
    sweep_dir = PAPER_DIR / "outdir" / f"sweep_{spec['sweep_id']}_{timestamp}"
    sweep_dir.mkdir(parents=True, exist_ok=False)
    logging.Formatter.converter = time.gmtime
    handler = logging.FileHandler(sweep_dir / "sweep.log", encoding="utf-8")
    handler.setFormatter(
        logging.Formatter(
            "%(asctime)sZ [%(levelname)s] %(message)s", "%Y-%m-%dT%H:%M:%S"
        )
    )
    logger.addHandler(handler)
    logger.addHandler(logging.StreamHandler(sys.stderr))
    logger.setLevel(logging.INFO)
    logger.propagate = False
    print(f"sweep directory: {sweep_dir}", file=sys.stderr, flush=True)
    return Coordinator(spec, sweep_dir, args.workers).run()


if __name__ == "__main__":
    raise SystemExit(main())
