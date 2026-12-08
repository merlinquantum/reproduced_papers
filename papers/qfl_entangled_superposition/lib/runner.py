"""Runtime entry point: ``train_and_evaluate(cfg, run_dir)``.

Writes the run artifacts required by the experiment-logging contract:
``run.log``, ``run_status.json``, ``config_snapshot.json`` (written by the
shared runtime) and ``metrics.json``.
"""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path

import torch

from runtime_lib.dtypes import dtype_torch

from .data import FederatedMnist
from .experiment_logging import (
    configure_logging,
    git_state,
    sha256,
    utc_now,
    write_json,
)
from .federated import train_federated
from .model import SlimmableQNN

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 1
PROJECT_DIR = Path(__file__).resolve().parents[1]
REQUIRED_SECTIONS = ("dataset", "model", "training", "federated")


def _require_sections(cfg: dict) -> None:
    missing = [name for name in REQUIRED_SECTIONS if name not in cfg]
    if missing:
        raise KeyError(f"Config is missing required sections: {missing}")


def _simulation_dtype(cfg: dict) -> torch.dtype:
    dtype = dtype_torch(cfg.get("dtype"))
    if dtype is None:
        raise ValueError("Config 'dtype' must be float32 or float64 for the simulator")
    return dtype


def _initial_status(cfg: dict, run_dir: Path, seed: int) -> dict:
    dataset_cfg = cfg["dataset"]
    # The optional "sweep" section is written by utils/run_sweep.py so that a
    # sweep coordinator and its runs agree on identifiers (logging contract).
    sweep = cfg.get("sweep") or {}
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
                "train": f"{dataset_cfg['num_devices']} devices x "
                f"{dataset_cfg['samples_per_device']} samples (Dirichlet alpha="
                f"{dataset_cfg['dirichlet_alpha']})",
                "validation": f"{dataset_cfg['validation_size']} samples held out from the MNIST train pool",
                "test": "MNIST test split, selected classes",
            },
            "preprocessing": f"area downsampling to {dataset_cfg['image_size']}x{dataset_cfg['image_size']}, pixels in [0,1]",
            "subset": f"classes {dataset_cfg['classes']}",
        },
        "selection": {
            "name": "none (paper-style fixed schedule; final-round parameters evaluated)",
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


def build_model(model_cfg: dict, dtype: torch.dtype):
    """Build the gate-model, MerLin or classical-baseline model.

    ``"statevector"`` is the gate-model reproduction, ``"merlin"`` the Phase 4
    photonic adaptation and ``"classical"`` the Phase 5 classical control.

    Parameters
    ----------
    model_cfg : dict
        ``model`` section of the configuration.
    dtype : torch.dtype
        Real simulation dtype.

    Returns
    -------
    SlimmableQNN, PhotonicSlimmableQNN or ClassicalSlimmableNet
        Model exposing ``initial_parameters``, ``states_per_depth`` and
        ``logits_from_states``.

    Raises
    ------
    ValueError
        If ``model.backend`` is unknown, or if a config sets an option that
        does not exist for the chosen backend.
    """
    backend = model_cfg["backend"]
    common = {
        "num_layers": model_cfg["num_layers"],
        "observable_scale": model_cfg["observable_scale"],
        "dtype": dtype,
        "init": model_cfg["init"],
        "init_scale": model_cfg["init_scale"],
    }
    if backend == "statevector":
        # The gate-model encoder uses rotations by pi * x; it has no scale option.
        if not math.isclose(model_cfg["encoding_scale"], math.pi):
            raise ValueError(
                "encoding_scale is a MerLin-only option; keep pi with backend 'statevector'"
            )
        return SlimmableQNN(
            model_cfg["architecture"],
            pixel_mapping=model_cfg["pixel_mapping"],
            readout=model_cfg["readout"],
            **common,
        )
    if backend == "merlin":
        # The photonic encoder and readout are fixed by the Phase 4 plan; refuse
        # gate-model variants instead of silently ignoring them.
        if (model_cfg["pixel_mapping"], model_cfg["readout"]) != (
            "rows",
            "z_per_qubit",
        ):
            raise ValueError(
                "pixel_mapping/readout variants are gate-model only; keep the defaults with backend 'merlin'"
            )
        from .model_merlin import PhotonicSlimmableQNN

        return PhotonicSlimmableQNN(
            model_cfg["architecture"],
            encoding_scale=model_cfg["encoding_scale"],
            **common,
        )
    if backend == "classical":
        # Phase 5 classical control: it reuses the gate model's fixed encoder
        # (pi * x rotations) and the per-class readout.
        if not math.isclose(model_cfg["encoding_scale"], math.pi):
            raise ValueError(
                "encoding_scale is a MerLin-only option; keep pi with backend 'classical'"
            )
        if model_cfg["readout"] != "z_per_qubit":
            raise ValueError("backend 'classical' supports only readout 'z_per_qubit'")
        from .model_classical import ClassicalSlimmableNet

        return ClassicalSlimmableNet(
            model_cfg["architecture"],
            pixel_mapping=model_cfg["pixel_mapping"],
            **common,
        )
    raise ValueError(
        f"Unknown model.backend '{backend}'; use 'statevector', 'merlin' or 'classical'"
    )


def train_and_evaluate(cfg, run_dir: Path) -> None:
    """Train one federated run, evaluate every depth and write the artifacts.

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
        If a required config section is missing.
    FileNotFoundError
        If ``config_snapshot.json`` or the MNIST archives are missing.
    """
    run_dir = Path(run_dir)
    configure_logging(run_dir / "run.log")
    _require_sections(cfg)
    seed = cfg["seed"]
    snapshot_path = run_dir / "config_snapshot.json"
    if not snapshot_path.is_file():
        raise FileNotFoundError(f"Expected runtime config snapshot at {snapshot_path}")

    status = _initial_status(cfg, run_dir, seed)
    status["config_sha256"] = sha256(snapshot_path)
    write_json(run_dir / "run_status.json", status)
    logger.info("RUN_STARTED | run_id=%s | seed=%s", status["run_id"], seed)
    try:
        model_cfg = cfg["model"]
        model = build_model(model_cfg, _simulation_dtype(cfg))
        data = FederatedMnist(cfg, seed)
        outcome = train_federated(cfg, data, model, seed)

        history = outcome["history"]
        metrics = {
            "seed": seed,
            "scheme": cfg["federated"]["scheme"],
            "backend": model_cfg["backend"],
            "architecture": model_cfg["architecture"],
            "dirichlet_alpha": cfg["dataset"]["dirichlet_alpha"],
            "avg_snr_db": cfg["federated"]["channel"]["avg_snr_db"],
            "power_fractions": outcome["power_fractions"],
            "decoding_probabilities": outcome["decoding_probabilities"],
            "final_test": history["test"][-1],
            "final_validation": history["validation"][-1],
            "rounds_with_update": int(sum(history["aggregated"])),
            "history": history,
        }
        metrics_path = run_dir / "metrics.json"
        write_json(metrics_path, metrics)
        torch.save(outcome["final_parameters"], run_dir / "final_parameters.pt")
        logger.info("METRICS_WRITTEN | path=%s", metrics_path.name)
        status.update(
            status="COMPLETED",
            completed_at=utc_now(),
            metrics_sha256=sha256(metrics_path),
        )
        write_json(run_dir / "run_status.json", status)
        logger.info(
            "RUN_COMPLETED | run_id=%s | final_test_accuracy=%s",
            status["run_id"],
            json.dumps([round(a, 4) for a in history["test"][-1]["accuracy"]]),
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
