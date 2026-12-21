"""Runtime entry point ``train_and_evaluate(cfg, run_dir)`` for the SlimQFL reproduction.

One call trains one federated run (one method, one seed, one channel setting)
and writes the artifacts of the experiment-logging contract:

- ``run.log``: lifecycle, per-round training progress and evaluations;
- ``run_status.json``: structured run state (``RUNNING`` -> ``COMPLETED``/``FAILED``);
- ``config_snapshot.json``: written by the shared runtime before this call;
- ``metrics.json``: final metrics, reception statistics and per-round history;
- ``final_parameters.pt``: final global parameter groups.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import torch

from runtime_lib.dtypes import dtype_torch

from .data import FederatedData
from .experiment_logging import (
    configure_logging,
    git_state,
    sha256,
    utc_now,
    write_json,
)
from .federated import train_federated
from .methods import resolve_method
from .models import build_model, group_sizes

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 1
PROJECT_DIR = Path(__file__).resolve().parents[1]
REQUIRED_SECTIONS = ("dataset", "model", "training", "federated", "channel")
FINAL_WINDOW = (
    10  # primary endpoint: mean test accuracy over the last 10 rounds (proxy D8)
)


def _require_sections(cfg: dict) -> None:
    missing = [name for name in REQUIRED_SECTIONS if name not in cfg]
    if missing:
        raise KeyError(f"Config is missing required sections: {missing}")


def _simulation_dtype(cfg: dict) -> torch.dtype:
    dtype = dtype_torch(cfg["dtype"])
    if dtype not in (torch.float32, torch.float64):
        raise ValueError("Config 'dtype' must be float32 or float64")
    return dtype


def _initial_status(cfg: dict, run_dir: Path, seed: int) -> dict:
    dataset_cfg = cfg["dataset"]
    sweep = cfg.get("sweep") or {}
    side = dataset_cfg["image_side"]
    return {
        "schema_version": SCHEMA_VERSION,
        "run_id": sweep.get("run_id", run_dir.name),
        "sweep_id": sweep.get("sweep_id"),
        "candidate": sweep.get("candidate"),
        "seed": seed,
        "repetition": sweep.get("repetition", 0),
        "status": "RUNNING",
        "started_at": utc_now(),
        "completed_at": None,
        "code": git_state(PROJECT_DIR),
        "dataset": {
            "name": dataset_cfg["name"],
            "splits": {
                "train": (
                    f"{cfg['federated']['num_devices']} devices x "
                    f"{dataset_cfg['samples_per_device']} IID samples from the training pool"
                ),
                "validation": f"{dataset_cfg['validation_size']} further training-pool samples",
                "test": "full test set of the selected classes",
            },
            "preprocessing": f"block-mean (inter-area) downscale to {side}x{side}, pixels in [0, 1]",
            "subset": str(dataset_cfg.get("classes", "AbdomenCT vs HeadCT")),
        },
        "selection": {
            "name": "none (fixed schedule; global model after every round evaluated)",
            "direction": "maximize",
            "split": "test",
            "checkpoint": f"mean of the last {FINAL_WINDOW} rounds and final round",
        },
        "log_path": "run.log",
        "config_path": "config_snapshot.json",
        "config_sha256": None,
        "metrics_path": "metrics.json",
        "metrics_sha256": None,
        "error": None,
    }


def train_and_evaluate(cfg, run_dir: Path) -> None:
    """Train one federated run, evaluate it and write the run artifacts.

    Parameters
    ----------
    cfg : dict
        Resolved configuration (defaults, overlays and CLI flags applied).
    run_dir : pathlib.Path
        Timestamped output directory created by the shared runtime, which has
        already written ``config_snapshot.json`` there.

    Raises
    ------
    KeyError
        If a required config section or key is missing.
    FileNotFoundError
        If ``config_snapshot.json`` or the dataset files are missing.
    """
    run_dir = Path(run_dir)
    configure_logging(
        run_dir / "run.log", level=getattr(logging, cfg["logging"]["level"].upper())
    )
    _require_sections(cfg)
    seed = int(cfg["seed"])
    snapshot_path = run_dir / "config_snapshot.json"
    if not snapshot_path.is_file():
        raise FileNotFoundError(f"Expected runtime config snapshot at {snapshot_path}")

    status = _initial_status(cfg, run_dir, seed)
    status["config_sha256"] = sha256(snapshot_path)
    write_json(run_dir / "run_status.json", status)
    logger.info(
        "RUN_STARTED | run_id=%s | seed=%d | method=%s | model=%s | noise_db=%s | u_whole=%s | aggregation=%s",
        status["run_id"],
        seed,
        cfg["federated"]["method"],
        cfg["model"]["kind"],
        cfg["channel"]["noise_power_db"],
        cfg["channel"]["u_whole"],
        cfg["federated"]["aggregation"],
    )
    try:
        device = torch.device(cfg["device"])
        dtype = _simulation_dtype(cfg)
        torch.set_num_threads(int(cfg["torch_threads"]))
        data = FederatedData(cfg, seed, dtype)
        logger.info("DATASET_READY | %s", data.description)
        model = build_model(cfg["model"], data.num_features, data.num_classes, dtype)
        sizes = group_sizes(model)
        method = resolve_method(cfg)
        trained_groups = sorted(
            {group for phase in method["phases"] for group in phase}
        )
        logger.info(
            "MODEL_READY | kind=%s | group_sizes=%s | trained_groups=%s | trainable_parameters=%d",
            cfg["model"]["kind"],
            sizes,
            trained_groups,
            sum(sizes[group] for group in trained_groups),
        )
        outcome = train_federated(cfg, data, model, seed, device)

        history = outcome["history"]
        window = history["test_accuracy"][-FINAL_WINDOW:]
        metrics = {
            "seed": seed,
            "method": method["name"],
            "dataset": cfg["dataset"]["name"],
            "model_kind": cfg["model"]["kind"],
            "phases": method["phases"],
            "messages": method["messages"],
            "aggregation": cfg["federated"]["aggregation"],
            "group_sizes": sizes,
            "trainable_parameters": sum(sizes[group] for group in trained_groups),
            "channel": outcome["channel_summary"],
            "num_devices": cfg["federated"]["num_devices"],
            "local_iterations": cfg["training"]["local_iterations"],
            "batch_size": cfg["training"]["batch_size"],
            "lr": cfg["training"]["lr"],
            "initial_test_accuracy": outcome["initial_test_accuracy"],
            "final_test_accuracy": history["test_accuracy"][-1],
            f"last{FINAL_WINDOW}_mean_test_accuracy": float(np.mean(window)),
            "final_validation_accuracy": history["validation_accuracy"][-1],
            f"last{FINAL_WINDOW}_mean_validation_accuracy": float(
                np.mean(history["validation_accuracy"][-FINAL_WINDOW:])
            ),
            "final_report": outcome["final_report"],
            "reception_totals": outcome["reception_totals"],
            "fraction_rounds_updated": outcome["fraction_rounds_updated"],
            "history": history,
        }
        metrics_path = run_dir / "metrics.json"
        torch.save(outcome["final_parameters"], run_dir / "final_parameters.pt")
        logger.info("ARTIFACT_WRITTEN | path=final_parameters.pt")
        write_json(metrics_path, metrics)
        logger.info("METRICS_WRITTEN | path=%s", metrics_path.name)
        status.update(
            status="COMPLETED",
            completed_at=utc_now(),
            metrics_sha256=sha256(metrics_path),
        )
        write_json(run_dir / "run_status.json", status)
        logger.info(
            "RUN_COMPLETED | run_id=%s | last%d_mean_test_accuracy=%.4f | final_test_accuracy=%.4f",
            status["run_id"],
            FINAL_WINDOW,
            metrics[f"last{FINAL_WINDOW}_mean_test_accuracy"],
            metrics["final_test_accuracy"],
        )
    except Exception as exc:
        status.update(
            status="FAILED",
            completed_at=utc_now(),
            error={"type": type(exc).__name__, "message": str(exc)},
        )
        write_json(run_dir / "run_status.json", status)
        logger.exception("RUN_FAILED | run_id=%s", status["run_id"])
        raise
