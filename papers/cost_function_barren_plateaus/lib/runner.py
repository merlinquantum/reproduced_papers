"""Runtime entry point: dispatch one configured experiment and write its evidence.

Every run directory receives (public reproduction contract):

- ``run.log``: lifecycle, per-iteration / per-grid-point progress, evaluations;
- ``config_snapshot.json``: written by the shared runtime before this runner;
- ``run_status.json``: RUNNING -> COMPLETED / FAILED with code, dataset,
  selection, artifact paths (relative to the run directory) and hashes;
- ``metrics.json``: structured results of the experiment;
- experiment tables (``*.csv``), arrays (``*.npz`` / ``*.npy``) and, with
  ``plot: true``, figures (``*.png``).
"""

from __future__ import annotations

import csv
import logging
import time
from pathlib import Path

import numpy as np

from runtime_lib.dtypes import dtype_label

from . import plotting
from .experiment_logging import (
    configure_logging,
    git_state,
    sha256,
    utc_now,
    write_json,
)
from .experiments import EXPERIMENTS, RunContext

logger = logging.getLogger(__name__)

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
STATUS_SCHEMA_VERSION = 1
_LOG_LEVELS = {"debug": logging.DEBUG, "info": logging.INFO, "warning": logging.WARNING}
# Only autoencoder_training produces parameters, and it keeps the last iterate
# (no best-checkpoint selection). The other experiments select nothing; their
# entry names the metrics.json key the verdict rests on, as in
# papers/power_of_QNN, because the logging contract requires a direction.
_SELECTIONS = {
    "warmup_variance": {
        "name": "all_global_closed_forms_in_ci and all_local_closed_forms_in_ci (reported, no selection)",
        "direction": "maximize",
        "split": "random_parameter_draws",
        "checkpoint": "n/a",
    },
    "narrow_gorge": {
        "name": "all_consistent_with_bounds (reported, no selection)",
        "direction": "maximize",
        "split": "random_parameter_draws",
        "checkpoint": "n/a",
    },
    "haar_variance": {
        "name": "all_global_consistent_with_theorem1 and all_local_consistent_with_theorem2 (reported, no selection)",
        "direction": "maximize",
        "split": "haar_circuit_draws",
        "checkpoint": "n/a",
    },
    "autoencoder_variance": {
        "name": "local-cost gradient variance vs n_B; larger means more trainable (reported, no selection)",
        "direction": "maximize",
        "split": "random_parameter_draws",
        "checkpoint": "n/a",
    },
    "faithfulness": {
        "name": "total_violations of C_L' <= C_G' <= n_B C_L' (reported, no selection)",
        "direction": "minimize",
        "split": "random_parameter_draws",
        "checkpoint": "n/a",
    },
    "autoencoder_training": {
        "name": "exact value of the trained cost (C_G' or C_L') at the last iterate (no model selection)",
        "direction": "minimize",
        "split": "train",
        "checkpoint": "final",
    },
    # Phase 4 MerLin adaptation.
    "photonic_variance": {
        "name": "local photonic-cost gradient variance vs photon number; larger means more trainable (reported, no selection)",
        "direction": "maximize",
        "split": "random_parameter_draws",
        "checkpoint": "n/a",
    },
    "photonic_training": {
        "name": "exact value of the trained photonic cost (C_G or C_L) at the last iterate (no model selection)",
        "direction": "minimize",
        "split": "train",
        "checkpoint": "final",
    },
}


def _validate_runtime_options(cfg: dict) -> None:
    device = str(cfg["device"]).lower()
    if device != "cpu":
        raise ValueError(
            f"device={cfg['device']!r}: this reproduction uses numpy simulators and runs on CPU only"
        )
    label = dtype_label(cfg["dtype"])
    if label != "float64":
        raise ValueError(
            f"dtype={label!r}: float64 is required; global-cost gradients reach 1e-16 and below"
        )


class _StatusWriter:
    """Keeps ``run_status.json`` current; progress rewrites are throttled to 1 per second."""

    def __init__(self, run_dir: Path, status: dict) -> None:
        self.path = run_dir / "run_status.json"
        self.status = status
        self._last_progress_write = 0.0

    def write(self) -> None:
        write_json(self.path, self.status)

    def progress(self, current: float, total: float, unit: str) -> None:
        self.status["progress"] = {"current": current, "total": total, "unit": unit}
        now = time.monotonic()
        if now - self._last_progress_write >= 1.0 or current >= total:
            self._last_progress_write = now
            self.write()


def _plot(experiment: str, run_dir: Path, metrics: dict) -> dict[str, str]:
    if experiment == "warmup_variance":
        return plotting.plot_warmup(
            run_dir, metrics["rows"], run_dir / "fig2_landscape.npz"
        )
    if experiment == "narrow_gorge":
        return plotting.plot_narrow_gorge(run_dir, metrics["rows"])
    if experiment == "haar_variance":
        return plotting.plot_haar_variance(run_dir, metrics["rows"])
    if experiment == "autoencoder_variance":
        return plotting.plot_autoencoder_variance(run_dir, metrics["rows"])
    if experiment == "autoencoder_training":
        with (run_dir / "iterations.csv").open(encoding="utf-8") as handle:
            records = [
                {
                    key: float(value) if key != "shot_increased" else value == "True"
                    for key, value in row.items()
                }
                for row in csv.DictReader(handle)
            ]
        return plotting.plot_training_run(
            run_dir, records, metrics["cost"], metrics["n_b"]
        )
    return {}


def train_and_evaluate(cfg: dict, run_dir: Path) -> None:
    """Run the experiment named by ``cfg["experiment"]`` and write its artifacts.

    Parameters
    ----------
    cfg : dict
        Resolved configuration after defaults, overlays and CLI flags.
    run_dir : pathlib.Path
        Timestamped output directory created by the shared runtime; must
        already contain ``config_snapshot.json``.

    Raises
    ------
    KeyError
        If a required config key is missing.
    ValueError
        For an unknown experiment, a non-CPU device or a non-float64 dtype.
    """
    run_dir = Path(run_dir)
    level_name = str(cfg["logging"]["level"]).lower()
    if level_name not in _LOG_LEVELS:
        raise ValueError(f"Unsupported logging.level {level_name!r}")
    configure_logging(run_dir / "run.log", level=_LOG_LEVELS[level_name])

    config_path = run_dir / "config_snapshot.json"
    if not config_path.exists():
        raise FileNotFoundError(
            f"{config_path} is missing; the shared runtime writes it before the runner"
        )
    sweep = cfg.get("sweep")  # set only by utils/run_sweep.py for sweep candidates
    status = {
        "schema_version": STATUS_SCHEMA_VERSION,
        "run_id": run_dir.name,
        "sweep_id": sweep["sweep_id"] if sweep else None,
        "candidate": sweep["candidate"] if sweep else None,
        "seed": cfg["seed"],
        "repetition": sweep["repetition"] if sweep else 0,
        "status": "RUNNING",
        "started_at": utc_now(),
        "completed_at": None,
        "code": git_state(REPOSITORY_ROOT),
        "dataset": None,
        "selection": _SELECTIONS.get(str(cfg["experiment"])),
        "log_path": "run.log",
        "config_path": "config_snapshot.json",
        "config_sha256": sha256(config_path),
        "metrics_path": None,
        "metrics_sha256": None,
        "error": None,
        "experiment": cfg["experiment"],
        "artifacts": {},
    }
    writer = _StatusWriter(run_dir, status)
    writer.write()
    logger.info(
        "RUN_STARTED | run_id=%s | experiment=%s | seed=%s | commit=%s | dirty=%s",
        status["run_id"],
        cfg["experiment"],
        cfg["seed"],
        status["code"]["commit"],
        status["code"]["dirty"],
    )
    try:
        _validate_runtime_options(cfg)
        experiment = str(cfg["experiment"])
        if experiment not in EXPERIMENTS:
            raise ValueError(
                f"Unknown experiment {experiment!r}; choose one of {sorted(EXPERIMENTS)}"
            )
        context = RunContext(
            run_dir=run_dir,
            rng=np.random.default_rng(int(cfg["seed"])),
            report_progress=writer.progress,
        )
        result = EXPERIMENTS[experiment](cfg, context)
        status["dataset"] = result.dataset
        artifacts = dict(result.artifacts)
        if bool(cfg["plot"]):
            artifacts.update(_plot(experiment, run_dir, result.metrics))
        metrics_path = run_dir / "metrics.json"
        write_json(metrics_path, result.metrics)
        logger.info("METRICS_WRITTEN | path=metrics.json")
        status.update(
            status="COMPLETED",
            completed_at=utc_now(),
            metrics_path="metrics.json",
            metrics_sha256=sha256(metrics_path),
            artifacts=artifacts,
        )
        writer.write()
        logger.info(
            "RUN_COMPLETED | run_id=%s | experiment=%s", status["run_id"], experiment
        )
    except Exception as exc:
        status.update(
            status="FAILED",
            completed_at=utc_now(),
            error={"type": type(exc).__name__, "message": str(exc)},
        )
        writer.write()
        logger.exception("RUN_FAILED | run_id=%s", status["run_id"])
        raise
