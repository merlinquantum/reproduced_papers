"""Runtime entry point: ``train_and_evaluate(cfg, run_dir)`` dispatching on ``cfg['experiment']``.

Experiments (LOG.md Experiment Inventory):

- ``calibration``: noise-scale calibration per task family (Synthetic Data Spec).
- ``regression``: E1 learning curve, E2 SSH transfer, E3 lambda sweep.
- ``spt_classification``: E5 string order and E6 shadow-kernel classification.
- ``cluster_ising``: E7 generalization to DMRG cluster-Ising ground states.
- ``topological``: E8 surface code vs trivial over depth, E9 control.
- ``renyi``: E10 Renyi-2 linear classifier vs TEE, raw vs MEM.

Every run writes ``run.log``, ``run_status.json``, ``config_snapshot.json`` and
``metrics.json`` (experiment-logging contract); evidence paths are relative.
"""

from __future__ import annotations

import logging
import uuid
from pathlib import Path

import numpy as np

from . import data as data_lib
from . import experiments
from .experiment_logging import (
    configure_logging,
    git_state,
    sha256,
    utc_now,
    write_json,
)

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 1
EXPERIMENTS = {
    "calibration": experiments.run_calibration,
    "regression": experiments.run_regression,
    "timing_benchmark": experiments.run_timing_benchmark,
    "spt_classification": experiments.run_spt_classification,
    "cluster_ising": experiments.run_cluster_ising,
    "topological": experiments.run_topological,
    "renyi": experiments.run_renyi,
}


def _to_jsonable(value):
    if isinstance(value, dict):
        return {str(k): _to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return _to_jsonable(value.tolist())
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def train_and_evaluate(cfg: dict, run_dir: Path) -> None:
    """Run one configured experiment and write its evidence into ``run_dir``.

    Parameters
    ----------
    cfg : dict
        Resolved configuration; ``cfg['experiment']`` selects the experiment.
    run_dir : pathlib.Path
        Timestamped run directory created by the shared runtime.

    Raises
    ------
    KeyError
        If the experiment name is unknown or a required config key is missing.
    """
    run_dir = Path(run_dir)
    level = getattr(
        logging, str(cfg.get("logging", {}).get("level", "info")).upper(), logging.INFO
    )
    configure_logging(run_dir / "run.log", level=level)
    experiment = cfg["experiment"]
    if experiment not in EXPERIMENTS:
        raise KeyError(
            f"unknown experiment {experiment!r}; expected one of {sorted(EXPERIMENTS)}"
        )

    repo_root = Path(__file__).resolve().parents[3]
    config_path = run_dir / "config_snapshot.json"
    if not config_path.exists():
        write_json(config_path, _to_jsonable(cfg))
    run_id = f"{run_dir.name}-{uuid.uuid4().hex[:6]}"
    status = {
        "schema_version": SCHEMA_VERSION,
        "run_id": run_id,
        "sweep_id": cfg.get("sweep_id"),
        "candidate": {"experiment": experiment, "variant": cfg.get("variant")},
        "seed": cfg.get("seed"),
        "repetition": cfg.get("seeds"),
        "status": "RUNNING",
        "started_at": utc_now(),
        "completed_at": None,
        "code": git_state(repo_root),
        "dataset": {
            "name": f"{data_lib.SUBSTITUTE_SLUG} (substitute-data, V4)",
            "splits": experiments.SPLITS[experiment],
            "preprocessing": experiments.PREPROCESSING[experiment],
            "subset": cfg.get("variant", "full"),
        },
        "selection": experiments.SELECTION[experiment],
        "log_path": "run.log",
        "config_path": "config_snapshot.json",
        "config_sha256": sha256(config_path),
        "metrics_path": None,
        "metrics_sha256": None,
        "error": None,
    }
    write_json(run_dir / "run_status.json", status)
    logger.info(
        "RUN_STARTED | run_id=%s | experiment=%s | variant=%s | seeds=%s",
        run_id,
        experiment,
        cfg.get("variant"),
        cfg.get("seeds"),
    )
    try:
        metrics, dataset_identity = EXPERIMENTS[experiment](cfg, run_dir)
        status["dataset"]["identity"] = dataset_identity
        metrics_path = run_dir / "metrics.json"
        write_json(
            metrics_path,
            _to_jsonable(
                {
                    "experiment": experiment,
                    "variant": cfg.get("variant"),
                    "evidence_level": "V4 substitute-data",
                    **metrics,
                }
            ),
        )
        logger.info("METRICS_WRITTEN | path=metrics.json")
        status.update(
            status="COMPLETED",
            completed_at=utc_now(),
            metrics_path="metrics.json",
            metrics_sha256=sha256(metrics_path),
        )
        write_json(run_dir / "run_status.json", _to_jsonable(status))
        logger.info("RUN_COMPLETED | run_id=%s", run_id)
    except Exception as exc:
        status.update(
            status="FAILED",
            completed_at=utc_now(),
            error={"type": type(exc).__name__, "message": str(exc)},
        )
        write_json(run_dir / "run_status.json", _to_jsonable(status))
        logger.exception("RUN_FAILED | run_id=%s", run_id)
        raise
