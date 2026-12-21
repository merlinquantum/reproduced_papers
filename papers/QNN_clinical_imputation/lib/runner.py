"""Runtime entry point for the arXiv:2606.03517 reproduction.

``cfg["experiment"]`` selects one of the experiments in
:mod:`lib.experiments`. The runner owns the run lifecycle and the evidence
files of the public reproduction contract:

- ``run.log`` and ``config_snapshot.json`` (written by the shared runtime),
- ``run_status.json`` (structured state, atomic),
- ``metrics.json`` (structured results),
- ``training_curves.json`` (imputation experiments only).
"""

from __future__ import annotations

import logging
from pathlib import Path

from .experiment_logging import git_state, sha256, utc_now, write_json
from .experiments import EXPERIMENTS

logger = logging.getLogger(__name__)

_REPO_ROOT = Path(__file__).resolve().parents[3]
_CONFIG_SNAPSHOT = "config_snapshot.json"
_METRICS = "metrics.json"


def train_and_evaluate(cfg, run_dir: Path) -> None:
    """Run the configured experiment and write its evidence files.

    Parameters
    ----------
    cfg : dict
        Resolved experiment configuration. ``experiment`` must be a key of
        ``lib.experiments.EXPERIMENTS``.
    run_dir : pathlib.Path
        Timestamped output directory created by the shared runtime.

    Returns
    -------
    None

    Raises
    ------
    ValueError
        If ``cfg["experiment"]`` is unknown.
    """
    run_dir = Path(run_dir)
    experiment = cfg["experiment"]
    if experiment not in EXPERIMENTS:
        raise ValueError(
            f"experiment must be one of {sorted(EXPERIMENTS)}, got {experiment!r}"
        )

    snapshot_path = run_dir / _CONFIG_SNAPSHOT
    status = {
        "schema_version": 1,
        "run_id": cfg["run_id"] or run_dir.name,
        "sweep_id": cfg["sweep_id"],
        "candidate": {"experiment": experiment, "config": cfg["description"]},
        "seed": cfg["seed"],
        "repetition": 0,
        "status": "RUNNING",
        "started_at": utc_now(),
        "completed_at": None,
        "code": git_state(_REPO_ROOT),
        "dataset": None,
        "selection": {
            "name": "validation_mse",
            "direction": "minimize",
            "split": "validation part of the training split",
            "checkpoint": "last epoch",
        },
        "log_path": "run.log",
        "config_path": _CONFIG_SNAPSHOT,
        "config_sha256": sha256(snapshot_path),
        "metrics_path": _METRICS,
        "metrics_sha256": None,
        "error": None,
    }
    status_path = run_dir / "run_status.json"
    write_json(status_path, status)
    logger.info(
        "RUN_STARTED | run_id=%s | experiment=%s | seed=%s | device=%s",
        status["run_id"],
        experiment,
        cfg["seed"],
        cfg["device"],
    )
    try:
        dataset, metrics = EXPERIMENTS[experiment](cfg, run_dir)
        write_json(run_dir / _METRICS, metrics)
        logger.info("METRICS_WRITTEN | path=%s", _METRICS)
        status.update(
            status="COMPLETED",
            completed_at=utc_now(),
            dataset=dataset,
            metrics_sha256=sha256(run_dir / _METRICS),
        )
        write_json(status_path, status)
        logger.info("RUN_COMPLETED | run_id=%s", status["run_id"])
    except Exception as exc:
        status.update(
            status="FAILED",
            completed_at=utc_now(),
            dataset={
                "name": None,
                "splits": None,
                "preprocessing": None,
                "subset": None,
            },
            error={"type": type(exc).__name__, "message": str(exc)},
        )
        write_json(status_path, status)
        logger.exception("RUN_FAILED | run_id=%s", status["run_id"])
        raise
