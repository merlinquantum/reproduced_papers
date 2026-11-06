"""Runtime entry point for the adaptive linear optics QML reproduction.

Artifacts written to ``run_dir`` (the public contract of every run):

- ``run.log``: lifecycle, per-instance progress and evaluation events;
- ``run_status.json``: structured status (logging contract, schema 1);
- ``config_snapshot.json``: written by the shared runtime;
- ``metrics.json``: ``{"experiment", "records", "summary", ...}`` from
  ``lib.experiments``.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

from runtime_lib.dtypes import dtype_label

from .experiment_logging import (
    configure_logging,
    git_state,
    sha256,
    utc_now,
    write_json,
)
from .experiments import EXPERIMENTS

LOGGER = logging.getLogger(__name__)
SCHEMA_VERSION = 1
REPO_ROOT = Path(__file__).resolve().parents[3]
LOG_LEVELS = {"debug": logging.DEBUG, "info": logging.INFO, "warning": logging.WARNING}
SUPPORTED_DEVICES = ("cpu",)
SUPPORTED_DTYPES = ("float64",)


def _validate_runtime_options(cfg: dict) -> None:
    # The oracle and the formulas are NumPy complex128 code. Lower precision
    # would hide the 1e-10 identity tolerance, and there is no GPU code path.
    if cfg["device"] not in SUPPORTED_DEVICES:
        raise ValueError(
            f"device must be one of {SUPPORTED_DEVICES}; got {cfg['device']!r}"
        )
    label = dtype_label(cfg["dtype"])
    if label not in SUPPORTED_DTYPES:
        raise ValueError(f"dtype must be one of {SUPPORTED_DTYPES}; got {label!r}")


def _dataset_identity(cfg: dict) -> dict:
    instances = cfg["instances"]
    return {
        "name": f"haar_random_adaptive_interferometers ({instances['family']} family)",
        "splits": ["instances"],
        "preprocessing": "none; U_0 and each outcome-dependent U_j drawn Haar-random from SeedSequence([seed, j, *prefix])",
        "subset": {"grid": instances["grid"], "seeds": instances["seeds"]},
    }


# No model is selected. Each experiment reports one primary metric where lower
# is better, recorded here so consumers know how to read metrics.json.
PRIMARY_METRICS = {
    "identities": "max abs error of Eqs. 26-28, 31, 34, 35, 39 vs oracle (pass if <= tolerance)",
    "scaling_probability": "Eq. 28 term count and median seconds per probability",
    "scaling_overlap": "Lemma 1 / Eq. 34 term count and median seconds per inner product",
    "adaptive_outcomes": "number of adaptive outcomes (Eq. 16) and max outcome probability",
    "algorithm1_shots": "mean abs error of the Algorithm 1 estimate vs exact targets",
    "gurvits": "mean abs error of the Gurvits estimate vs exact Ryser permanent",
    "merlin_crosscheck": "max abs difference of MerLin FeedForwardBlock vs oracle and closed forms (pass if <= tolerance)",
    "svm_theory": "consistency gaps of Algorithms 2-5 (Eq. 24 vs post-selected label probability; kernel symmetry, diagonal, spectrum; train/predict kernel mismatch)",
}


def _selection(experiment: str) -> dict:
    return {
        "name": f"no model selection; primary metric: {PRIMARY_METRICS[experiment]}",
        "direction": "minimize",
        "split": "instances (seeded Haar draws; no train/test split)",
        "checkpoint": "not applicable (no training)",
    }


def train_and_evaluate(cfg: dict, run_dir: Path) -> None:
    """Run the configured experiment and write its evidence to ``run_dir``.

    Parameters
    ----------
    cfg : dict
        Resolved configuration after defaults, overlays and CLI flags. Needs
        ``experiment``, ``instances``, ``device``, ``dtype``, ``logging`` and
        the block named after the experiment.
    run_dir : pathlib.Path
        Timestamped output directory created by the shared runtime.

    Raises
    ------
    KeyError
        If a required config key is missing.
    ValueError
        If the experiment, device or dtype is not supported.
    """
    run_dir = Path(run_dir)
    configure_logging(
        run_dir / "run.log", level=LOG_LEVELS[str(cfg["logging"]["level"]).lower()]
    )
    experiment = cfg["experiment"]
    if experiment not in EXPERIMENTS:
        raise ValueError(
            f"Unknown experiment {experiment!r}; expected one of {sorted(EXPERIMENTS)}"
        )
    _validate_runtime_options(cfg)

    config_path = run_dir / "config_snapshot.json"
    status = {
        "schema_version": SCHEMA_VERSION,
        "run_id": run_dir.name,
        "sweep_id": cfg.get("sweep_id"),
        "candidate": {"experiment": experiment, "description": cfg["description"]},
        "seed": cfg["instances"]["seeds"],
        "repetition": None,
        "status": "RUNNING",
        "started_at": utc_now(),
        "completed_at": None,
        "code": git_state(REPO_ROOT),
        "dataset": _dataset_identity(cfg),
        "selection": _selection(experiment),
        "log_path": "run.log",
        "config_path": config_path.name,
        "config_sha256": sha256(config_path) if config_path.exists() else None,
        "metrics_path": "metrics.json",
        "metrics_sha256": None,
        "error": None,
    }
    write_json(run_dir / "run_status.json", status)
    LOGGER.info(
        "RUN_STARTED | run_id=%s | experiment=%s | seeds=%s | device=%s",
        run_dir.name,
        experiment,
        cfg["instances"]["seeds"],
        cfg["device"],
    )
    try:
        started = time.perf_counter()
        LOGGER.info(
            "DATASET_READY | name=haar_random_adaptive_interferometers | grid_points=%d | seeds=%d",
            len(cfg["instances"]["grid"]),
            len(cfg["instances"]["seeds"]),
        )

        def progress(done: int, total: int, record: dict) -> None:
            fields = " | ".join(
                f"{key}={record[key]}"
                for key in (
                    "sweep",
                    "kind",
                    "m",
                    "n",
                    "k",
                    "r",
                    "size",
                    "seed",
                    "max_error",
                    "passed",
                )
                if key in record
            )
            LOGGER.info("EVAL_UNIT_COMPLETED | unit=%d/%d | %s", done, total, fields)

        LOGGER.info("EVALUATION_STARTED | experiment=%s", experiment)
        outcome = EXPERIMENTS[experiment](cfg, progress)
        LOGGER.info(
            "EVALUATION_COMPLETED | experiment=%s | records=%d | summary=%s",
            experiment,
            len(outcome["records"]),
            outcome["summary"],
        )
        metrics = {
            "experiment": experiment,
            "elapsed_seconds": time.perf_counter() - started,
            **outcome,
        }
        metrics_path = run_dir / "metrics.json"
        write_json(metrics_path, metrics)
        LOGGER.info(
            "METRICS_WRITTEN | path=%s | elapsed_s=%.1f",
            metrics_path.name,
            metrics["elapsed_seconds"],
        )
        status.update(
            status="COMPLETED",
            completed_at=utc_now(),
            metrics_sha256=sha256(metrics_path),
        )
        write_json(run_dir / "run_status.json", status)
        LOGGER.info("RUN_COMPLETED | run_id=%s", run_dir.name)
    except Exception as exc:
        status.update(
            status="FAILED",
            completed_at=utc_now(),
            error={"type": type(exc).__name__, "message": str(exc)},
        )
        write_json(run_dir / "run_status.json", status)
        LOGGER.exception("RUN_FAILED | run_id=%s", run_dir.name)
        raise
