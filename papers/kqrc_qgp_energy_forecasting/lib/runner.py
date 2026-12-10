"""Runtime entry point for the KQRC-RM / QGP smart-meter forecasting reproduction.

``train_and_evaluate`` dispatches ``cfg["experiment"]["name"]`` to ``lib/experiments.py``
and writes the logging-contract evidence. The shared runtime writes ``run.log`` and
``config_snapshot.json``; this module adds ``run_status.json``, ``metrics.json`` (summary)
and ``records.json`` (one row per unit x window x model x seed, predictions in kWh).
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
from .experiments import EXPERIMENTS

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 1
REPO_ROOT = Path(__file__).resolve().parents[3]


def _json_default(value):
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"Not JSON serialisable: {type(value).__name__}")


def _replace_dtype_specs(node):
    """DtypeSpec is a tuple subclass holding a torch.dtype; store its label instead."""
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
    if name in ("kqrc_benchmark", "kqrc_scaling"):
        return {
            "name": "readout (L, gamma, lambda), KQRC phi and ESN hyperparameters: closed-form LOO MSE "
            "on training-window pairs, mean over horizons",
            "direction": "minimize",
            "split": "train (15-hour window)",
            "checkpoint": "final",
        }
    if name in ("qgp_groups", "qgp_utility"):
        return {
            "name": "GP hyperparameters by marginal likelihood; QGP lr and classical restarts by final train NLL",
            "direction": "minimize",
            "split": "train (15-hour window)",
            "checkpoint": "final",
        }
    return {
        "name": "none (diagnostics)",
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
        ``lib.experiments.EXPERIMENTS``), ``params.<name>``, ``dataset``, ``protocol``,
        ``seed`` and ``device``.
    run_dir : pathlib.Path
        Timestamped output directory created by the shared runtime.

    Raises
    ------
    KeyError
        If a required configuration key is missing or the experiment is unknown.
    """
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    name = data.require(data.require(cfg, "experiment", ""), "name", "experiment")
    if name not in EXPERIMENTS:
        raise KeyError(
            f"Unknown experiment {name!r}; choose one of {sorted(EXPERIMENTS)}"
        )
    data.require(data.require(cfg, "params", ""), name, "params")
    seed = int(cfg["seed"])
    device = cfg["device"]

    config_path = run_dir / "config_snapshot.json"
    if not config_path.exists():
        _write_json_file(
            config_path, cfg
        )  # direct calls (tests, notebook) bypass the runtime snapshot
    dataset_cfg = cfg["dataset"]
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
            "name": "GoiEner smart meters (Zenodo 7362094), substitute for the paper's E.ON set",
            "splits": f"rolling windows: {cfg['protocol']['n_train']} h train -> {cfg['protocol']['n_test']} h forecast, "
            f"starts {cfg['protocol']['window_starts']}",
            "preprocessing": "per-customer min-max on the training window; predictions in kWh",
            "subset": f"{dataset_cfg['n_customers']} customers with mean >= {dataset_cfg['min_mean_kwh']} kWh/h "
            f"(acquisition rank order); greedy {dataset_cfg['correlated_size']}-customer correlated subset "
            f"on hours <= {dataset_cfg['selection_end']}",
            "data_root": str(data.resolve_data_root(cfg)),
            "fingerprint": None,
        },
        "selection": _selection(name),
        "log_path": "run.log",
        "config_path": "config_snapshot.json",
        "config_sha256": sha256(config_path),
        "metrics_path": "metrics.json",
        "metrics_sha256": None,
        "records_path": "records.json",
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
        smart_meter = data.load_smart_meter(cfg)
        status["dataset"]["fingerprint"] = smart_meter.fingerprint
        write_json(run_dir / "run_status.json", status)
        logger.info(
            "DATASET_READY | customers=%d | hours=%d | fingerprint=%s",
            len(smart_meter.ids),
            len(smart_meter.timestamps),
            smart_meter.fingerprint[:16],
        )
        started = time.perf_counter()
        summary, records = EXPERIMENTS[name](cfg, seed, device, smart_meter)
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
