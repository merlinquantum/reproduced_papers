"""Runtime entry point for the learning_beyond_mnls reproduction.

``train_and_evaluate`` dispatches ``cfg["experiment"]["name"]`` to one of the
experiments in ``lib/experiments.py`` and writes the evidence files of the
logging contract. The shared runtime already writes ``run.log`` and
``config_snapshot.json`` into ``run_dir``; this module adds:

* ``run_status.json``: lifecycle, provenance and artifact hashes;
* ``metrics.json``: the experiment summary (analytic values next to measured ones);
* ``records.json``: one record per draw or fit, for Phase 3 analysis.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import numpy as np

from runtime_lib.dtypes import DtypeSpec

from . import data
from .experiment_logging import git_state, sha256, utc_now, write_json
from .experiments import EXPERIMENTS as PAPER_EXPERIMENTS
from .photonic_experiments import PHOTONIC_EXPERIMENTS

# Paper checks E1-E11 plus the Phase 4 photonic adaptation P5, P11 (kept separate in code).
EXPERIMENTS = {**PAPER_EXPERIMENTS, **PHOTONIC_EXPERIMENTS}

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 1
REPO_ROOT = Path(__file__).resolve().parents[3]


def _json_default(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"Not JSON serialisable: {type(value).__name__}")


def _replace_dtype_specs(node):
    """Replace runtime DtypeSpec values by their label.

    DtypeSpec is a tuple subclass holding a ``torch.dtype``, so ``json`` would
    serialise it as a list and fail on the torch element instead of calling
    ``default``.
    """
    if isinstance(node, DtypeSpec):
        return node.label
    if isinstance(node, dict):
        return {key: _replace_dtype_specs(value) for key, value in node.items()}
    if isinstance(node, list):
        return [_replace_dtype_specs(value) for value in node]
    return node


def _write_json_file(path: Path, value) -> None:
    path.write_text(
        json.dumps(
            _replace_dtype_specs(value), indent=2, sort_keys=True, default=_json_default
        )
        + "\n",
        encoding="utf-8",
    )


def _selection(name: str) -> dict:
    if name == "e11_vqc_vs_mnls":
        return {
            "name": "final train MSE over the lr grid (per VQC configuration)",
            "direction": "minimize",
            "split": "train",
            "checkpoint": "final",
        }
    return {
        "name": "none: no model selection (analytic checks)",
        "direction": "minimize",
        "split": "none",
        "checkpoint": "final",
    }


def train_and_evaluate(cfg: dict, run_dir: Path) -> None:
    """Run the configured experiment and write its artifacts.

    Parameters
    ----------
    cfg : dict
        Resolved configuration. Requires ``experiment.name`` (a key of
        ``lib.experiments.EXPERIMENTS``), ``params.<experiment name>``, ``seed`` and
        ``device``.
    run_dir : pathlib.Path
        Timestamped output directory created by the shared runtime.

    Raises
    ------
    KeyError
        If a required configuration key is missing or the experiment is unknown.
    """
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    name = cfg["experiment"]["name"]
    if name not in EXPERIMENTS:
        raise KeyError(
            f"Unknown experiment {name!r}; choose one of {sorted(EXPERIMENTS)}"
        )
    params = cfg["params"][name]
    seed = int(cfg["seed"])
    device = cfg["device"]
    experiment_fn, has_training = EXPERIMENTS[name]

    config_path = run_dir / "config_snapshot.json"
    if not config_path.exists():
        # Direct calls (tests, notebook) bypass the shared runtime's snapshot.
        _write_json_file(config_path, cfg)
    status = {
        "schema_version": SCHEMA_VERSION,
        "run_id": run_dir.name,
        "sweep_id": None,
        "candidate": {"experiment": name},
        "seed": seed,
        "repetition": None,
        "status": "RUNNING",
        "started_at": utc_now(),
        "completed_at": None,
        "code": git_state(REPO_ROOT),
        "dataset": {
            "name": "synthetic (paper's own distributions, LOG.md Synthetic Data Specification S1-S5)",
            "splits": "generated per grid point from keyed seed streams; train/test where applicable",
            "preprocessing": "none",
            "subset": "none",
            "data_root": data.resolve_data_root(cfg),
        },
        "selection": _selection(name),
        "log_path": "run.log",
        "config_path": "config_snapshot.json",
        "config_sha256": sha256(config_path),
        "metrics_path": "metrics.json",
        "metrics_sha256": None,
        "records_path": "records.json",
        "has_training": has_training,
        "device": device,
        "error": None,
    }
    write_json(run_dir / "run_status.json", status)
    logger.info(
        "RUN_STARTED | run_id=%s | experiment=%s | seed=%d | device=%s",
        status["run_id"],
        name,
        seed,
        device,
    )
    try:
        logger.info(
            "DATASET_READY | generator=synthetic S1-S5 | keyed streams from seed=%d | nothing read from disk",
            seed,
        )
        logger.info("EVALUATION_STARTED | experiment=%s", name)
        started = time.perf_counter()
        summary, records = experiment_fn(params, seed, device)
        elapsed = time.perf_counter() - started
        _write_json_file(run_dir / "records.json", records)
        logger.info("Wrote records: records.json (%d records)", len(records))
        metrics = {
            "experiment": name,
            "seed": seed,
            "wall_clock_seconds": elapsed,
            "n_records": len(records),
            **summary,
        }
        _write_json_file(run_dir / "metrics.json", metrics)
        logger.info(
            "METRICS_WRITTEN | path=metrics.json | wall_clock_seconds=%.2f", elapsed
        )
        status.update(
            status="COMPLETED",
            completed_at=utc_now(),
            metrics_sha256=sha256(run_dir / "metrics.json"),
        )
        write_json(run_dir / "run_status.json", status)
        logger.info("RUN_COMPLETED | run_id=%s", status["run_id"])
    except Exception as exc:
        status.update(
            status="FAILED",
            completed_at=utc_now(),
            error={"type": type(exc).__name__, "message": str(exc)},
        )
        write_json(run_dir / "run_status.json", status)
        logger.exception("RUN_FAILED | run_id=%s", status["run_id"])
        raise
