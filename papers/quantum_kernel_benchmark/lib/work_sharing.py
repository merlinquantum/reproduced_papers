"""Share one study list between concurrent sweeps.

A CPU job and a GPU job can work through the same configuration at the same
time. Three mechanisms keep them from repeating work:

* **Feature window.** A run only considers studies whose dataset has between
  ``min_features`` and ``max_features`` features (= qubits for the fixed
  architecture of E1 / E2), for example only the 13- to 15-qubit studies on a
  GPU.
* **Finished studies.** Studies whose ``study_id`` appears in a
  ``results.jsonl`` of an earlier sweep directory are skipped.
* **Claims.** Before a study starts, its runner creates
  ``<claims_dir>/<study_index>.claim`` with ``O_CREAT | O_EXCL``; creation is
  atomic, so exactly one runner gets each study. A ``<study_index>.done`` file
  is written after the study's result row. A claim without a ``.done`` file
  whose owner job no longer runs is an orphan; :func:`release_orphan_claims`
  deletes it so the study runs again.

The study order decides who takes what: CPU workers go from cheap to expensive
studies and GPU workers from expensive to cheap, so a GPU that becomes free
late still takes the studies it accelerates most.
"""

from __future__ import annotations

import json
import os
import socket
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .experiment_logging import utc_now, write_json

STUDY_ORDERS = ("index", "cost_ascending", "cost_descending")


def in_feature_window(
    num_features: int, min_features: int | None, max_features: int | None
) -> bool:
    """Return whether a dataset width lies inside the configured window.

    Parameters
    ----------
    num_features : int
        Number of dataset features.
    min_features, max_features : int or None
        Inclusive bounds; None leaves that side open.

    Returns
    -------
    bool
        True when the width is inside the window.
    """
    if min_features is not None and num_features < int(min_features):
        return False
    return max_features is None or num_features <= int(max_features)


def study_cost_rank(study) -> tuple[int, int]:
    """Return the sort key of a study's expected cost.

    Simulation cost grows with ``2**num_qubits`` and linearly with the number
    of layers, and n_qubits equals the number of features in E1 / E2. Classical
    baselines and architecture-tuned studies have no fixed layer count and
    rank as zero layers.
    """
    return (int(study.dataset.num_features), int(study.num_layers or 0))


def order_studies(indexed_studies: list[tuple[int, Any]], order: str) -> list[tuple]:
    """Sort ``(study_index, study)`` pairs into the configured order.

    Parameters
    ----------
    indexed_studies : list of tuple
        Pairs of global study index and :class:`lib.hpo.StudySpec`.
    order : str
        ``"index"`` (unchanged), ``"cost_ascending"`` or ``"cost_descending"``.
        Ties keep the global index order.

    Returns
    -------
    list of tuple
        The pairs in the requested order.

    Raises
    ------
    ValueError
        If ``order`` is unknown.
    """
    if order == "index":
        return list(indexed_studies)
    if order == "cost_ascending":
        return sorted(indexed_studies, key=lambda p: (*study_cost_rank(p[1]), p[0]))
    if order == "cost_descending":
        return sorted(
            indexed_studies,
            key=lambda p: (*(-v for v in study_cost_rank(p[1])), p[0]),
        )
    raise ValueError(f"Unknown study order '{order}'; expected one of {STUDY_ORDERS}.")


def iter_result_files(sweep_dir: Path) -> list[Path]:
    """Return every ``results.jsonl`` a sweep's workers wrote.

    Shard runs (``shard_*/run_*``) and queue workers (``worker_*/run_*``) are
    both covered; runs of failed or cancelled jobs count too, because every
    line is a finished study.
    """
    return sorted(sweep_dir.glob("shard_*/run_*/results.jsonl")) + sorted(
        sweep_dir.glob("worker_*/run_*/results.jsonl")
    )


def collect_finished_rows(sweep_dirs: Iterable[Path]) -> list[dict[str, Any]]:
    """Read the result rows of all finished studies of several sweeps.

    Parameters
    ----------
    sweep_dirs : iterable of pathlib.Path
        Sweep directories.

    Returns
    -------
    list of dict
        One row per line, with the source file in ``_source``.

    Raises
    ------
    FileNotFoundError
        If a sweep directory does not exist.
    """
    rows = []
    for sweep_dir in sweep_dirs:
        sweep_dir = Path(sweep_dir)
        if not sweep_dir.is_dir():
            raise FileNotFoundError(f"Sweep directory {sweep_dir} does not exist.")
        for path in iter_result_files(sweep_dir):
            with path.open("r", encoding="utf-8") as handle:
                for line in handle:
                    if line.strip():
                        row = json.loads(line)
                        row["_source"] = str(path)
                        rows.append(row)
    return rows


def finished_study_ids(sweep_dirs: Iterable[Path]) -> dict[str, str]:
    """Map the ``study_id`` of every finished study to its result file."""
    return {
        row["study_id"]: row["_source"] for row in collect_finished_rows(sweep_dirs)
    }


@dataclass(frozen=True)
class ClaimOwner:
    """Identity written into a claim file.

    Attributes
    ----------
    job_id : str
        Slurm job id, or ``local-<host>-<pid>`` outside Slurm.
    restart : int
        Slurm restart count of the job (``SLURM_RESTART_COUNT``).
    host : str
        Host name of the worker.
    pid : int
        Worker process id.
    run_dir : str
        Run directory of the worker.
    device : str
        Simulation device of the worker.
    """

    job_id: str
    restart: int
    host: str
    pid: int
    run_dir: str
    device: str

    @classmethod
    def from_environment(cls, run_dir: Path, device: str) -> ClaimOwner:
        """Build the owner of this process from the Slurm environment."""
        host = socket.gethostname()
        pid = os.getpid()
        job_id = os.environ.get("SLURM_JOB_ID") or f"local-{host}-{pid}"
        return cls(
            job_id=str(job_id),
            restart=int(os.environ.get("SLURM_RESTART_COUNT", "0")),
            host=host,
            pid=pid,
            run_dir=str(run_dir),
            device=str(device),
        )


def claim_path(claims_dir: Path, study_index: int) -> Path:
    """Return the claim file of a study."""
    return Path(claims_dir) / f"{int(study_index):06d}.claim"


def done_path(claims_dir: Path, study_index: int) -> Path:
    """Return the completion marker of a study."""
    return Path(claims_dir) / f"{int(study_index):06d}.done"


def read_claim(path: Path) -> dict[str, Any]:
    """Read a claim file; a file still being written reads as an unknown owner."""
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (json.JSONDecodeError, FileNotFoundError):
        return {"job_id": "unknown", "restart": 0}


class StudyClaims:
    """Atomic per-study claims in a directory shared by concurrent jobs.

    Parameters
    ----------
    claims_dir : pathlib.Path
        Directory of the claim files; created if missing.
    owner : ClaimOwner
        Identity of this worker.
    """

    def __init__(self, claims_dir: Path, owner: ClaimOwner):
        self.claims_dir = Path(claims_dir)
        self.claims_dir.mkdir(parents=True, exist_ok=True)
        self.owner = owner

    def claim(self, study_index: int, study_id: str) -> dict[str, Any] | None:
        """Try to take a study.

        Returns
        -------
        dict or None
            None when this worker now owns the study; otherwise the record of
            the claim that was already there.
        """
        path = claim_path(self.claims_dir, study_index)
        try:
            descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        except FileExistsError:
            return read_claim(path)
        record = {
            "study_index": int(study_index),
            "study_id": study_id,
            "claimed_at": utc_now(),
            **asdict(self.owner),
        }
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(record, handle, sort_keys=True)
            handle.flush()
            os.fsync(handle.fileno())
        return None

    def mark_done(self, study_index: int, study_id: str) -> None:
        """Record that the study's result row has been written."""
        write_json(
            done_path(self.claims_dir, study_index),
            {
                "study_index": int(study_index),
                "study_id": study_id,
                "completed_at": utc_now(),
                "job_id": self.owner.job_id,
                "run_dir": self.owner.run_dir,
            },
        )


def release_orphan_claims(
    claims_dir: Path,
    live_job_ids: Iterable[str],
    current_job_id: str | None = None,
    current_restart: int = 0,
) -> list[int]:
    """Delete claims whose owner died before the study finished.

    A claim is an orphan when it has no ``.done`` marker and either its job is
    not in ``live_job_ids`` or it is an earlier incarnation (lower restart
    count) of the current, requeued job.

    Parameters
    ----------
    claims_dir : pathlib.Path
        Directory of the claim files.
    live_job_ids : iterable of str
        Ids of the jobs that are still queued or running.
    current_job_id : str or None
        Id of the calling job. Default value is None.
    current_restart : int
        Restart count of the calling job. Default value is 0.

    Returns
    -------
    list of int
        Study indices whose claims were released.
    """
    live = {str(job_id) for job_id in live_job_ids}
    released = []
    for path in sorted(Path(claims_dir).glob("*.claim")):
        study_index = int(path.stem)
        if done_path(claims_dir, study_index).exists():
            continue
        record = read_claim(path)
        job_id = str(record.get("job_id"))
        earlier_incarnation = job_id == str(current_job_id) and int(
            record.get("restart", 0)
        ) < int(current_restart)
        if job_id not in live or earlier_incarnation:
            path.unlink(missing_ok=True)
            released.append(study_index)
    return released
