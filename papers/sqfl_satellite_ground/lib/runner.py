"""Runtime entry point: ``train_and_evaluate(cfg, run_dir)``.

One call trains one federated run (one method, one seed, one channel setting)
and writes the artifacts of the experiment-logging contract:

- ``run.log``: lifecycle, per-round progress and evaluations;
- ``run_status.json``: structured run state (``RUNNING`` -> ``COMPLETED`` or
  ``FAILED``);
- ``config_snapshot.json``: written by the shared runtime before this call;
- ``metrics.json``: final metrics and the per-round history;
- ``final_parameters.pt``: the final global (or per-device, for Standalone)
  parameter tensors.
"""

from __future__ import annotations

import logging
from pathlib import Path

import torch

from runtime_lib.dtypes import dtype_torch

from .data import FederatedMiniMnist
from .experiment_logging import (
    configure_logging,
    git_state,
    sha256,
    utc_now,
    write_json,
)
from .federated import train_federated
from .models import build_model

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 1
PROJECT_DIR = Path(__file__).resolve().parents[1]
REQUIRED_SECTIONS = ("dataset", "model", "training", "federated", "channel")


def _require_sections(cfg: dict) -> None:
    missing = [name for name in REQUIRED_SECTIONS if name not in cfg]
    if missing:
        raise KeyError(f"Config is missing required sections: {missing}")


def _simulation_dtype(cfg: dict) -> torch.dtype:
    dtype = dtype_torch(cfg.get("dtype"))
    if dtype not in (torch.float32, torch.float64):
        raise ValueError("Config 'dtype' must be float32 or float64")
    return dtype


def _initial_status(cfg: dict, run_dir: Path, seed: int) -> dict:
    dataset_cfg = cfg["dataset"]
    # The optional "sweep" section is written by a sweep coordinator so that the
    # coordinator and its runs agree on identifiers (logging contract).
    sweep = cfg.get("sweep") or {}
    height, width = dataset_cfg["image_shape"]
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
                    f"{dataset_cfg['num_devices']} devices x "
                    f"{dataset_cfg['samples_per_device']} samples "
                    f"(Dirichlet alpha={dataset_cfg['dirichlet_alpha']})"
                ),
                "validation": (
                    f"{dataset_cfg['validation_size']} samples held out from the "
                    "MNIST train pool"
                ),
                "test": "MNIST test split, selected classes",
            },
            "preprocessing": (
                f"area downsampling to {height}x{width}, pixels in [0, 1]"
            ),
            "subset": f"classes {dataset_cfg['classes']}",
        },
        "selection": {
            "name": "none (fixed schedule; final-round global model evaluated)",
            "direction": "maximize",
            "split": "test",
            "checkpoint": "final round",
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
        Timestamped output directory created by the shared runtime. The runtime
        has already written ``config_snapshot.json`` there.

    Raises
    ------
    KeyError
        If a required config section or key is missing.
    FileNotFoundError
        If ``config_snapshot.json`` or the MNIST archives are missing.
    """
    run_dir = Path(run_dir)
    configure_logging(run_dir / "run.log")
    _require_sections(cfg)
    seed = int(cfg["seed"])
    snapshot_path = run_dir / "config_snapshot.json"
    if not snapshot_path.is_file():
        raise FileNotFoundError(f"Expected runtime config snapshot at {snapshot_path}")

    status = _initial_status(cfg, run_dir, seed)
    status["config_sha256"] = sha256(snapshot_path)
    write_json(run_dir / "run_status.json", status)
    logger.info(
        "RUN_STARTED | run_id=%s | seed=%d | method=%s | model=%s | scheme=%s",
        status["run_id"],
        seed,
        cfg["federated"]["method_label"],
        cfg["model"]["kind"],
        cfg["federated"]["scheme"],
    )
    try:
        device = torch.device(cfg["device"])
        dtype = _simulation_dtype(cfg)
        data = FederatedMiniMnist(cfg, seed)
        model = build_model(
            cfg["model"],
            data.num_features,
            data.num_classes,
            dtype,
            local_training=cfg["training"]["local_training"],
        )
        outcome = train_federated(cfg, data, model, seed, device, dtype)

        history = outcome["history"]
        metrics = {
            "seed": seed,
            "method_label": cfg["federated"]["method_label"],
            "scheme": cfg["federated"]["scheme"],
            "local_training": cfg["training"]["local_training"],
            "model_kind": cfg["model"]["kind"],
            "parameter_counts": model.group_sizes(),
            "dirichlet_alpha": cfg["dataset"]["dirichlet_alpha"],
            "channel": outcome["channel_summary"],
            "final_test_accuracy": history["test_accuracy"][-1],
            "final_validation_accuracy": history["validation_accuracy"][-1],
            "last5_mean_test_accuracy": sum(history["test_accuracy"][-5:])
            / len(history["test_accuracy"][-5:]),
            "decode_rates": outcome["decode_rates"],
            "history": history,
        }
        metrics_path = run_dir / "metrics.json"
        write_json(metrics_path, metrics)
        torch.save(outcome["final_parameters"], run_dir / "final_parameters.pt")
        logger.info("ARTIFACT_WRITTEN | path=final_parameters.pt")
        logger.info("METRICS_WRITTEN | path=%s", metrics_path.name)
        status.update(
            status="COMPLETED",
            completed_at=utc_now(),
            metrics_sha256=sha256(metrics_path),
        )
        write_json(run_dir / "run_status.json", status)
        logger.info(
            "RUN_COMPLETED | run_id=%s | final_test_accuracy=%.4f",
            status["run_id"],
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
