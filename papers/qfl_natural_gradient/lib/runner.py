"""Runtime entry point: ``train_and_evaluate(cfg, run_dir)``.

Writes the artifacts required by the experiment-logging contract:
``run.log``, ``run_status.json``, ``config_snapshot.json`` (written by the shared
runtime) and ``metrics.json``, plus ``final_parameters.pt``.
"""

from __future__ import annotations

import logging
from pathlib import Path

import torch

from runtime_lib.dtypes import dtype_torch

from .classical import ClassicalMLP
from .data import build_task
from .experiment_logging import (
    configure_logging,
    git_state,
    sha256,
    utc_now,
    write_json,
)
from .federated import OPTIMIZERS, train_federated
from .vqc import VQCSimulator
from .vqc_merlin import MerlinVQC

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 1
PROJECT_DIR = Path(__file__).resolve().parents[1]
REQUIRED_KEYS = {
    "dataset": (
        "classes",
        "validation_fraction",
        "max_train_samples",
        "max_test_samples",
        "reduction",
    ),
    "model": ("backend", "readout_scale", "init", "init_scale"),
    "federated": ("num_clients", "partition", "local_batch_size"),
    "training": ("optimizer", "lr", "steps", "eval_every", "cost_targets"),
    "natural_gradient": ("metric_scale", "damping"),
}
# Extra model keys per backend: "gate" is the paper's circuit, "merlin" the photonic
# adaptation, "classical" the parameter-matched MLP control (Phase 5).
BACKEND_MODEL_KEYS = {
    "gate": ("num_qubits", "num_layers"),
    "merlin": ("n_modes", "n_photons", "encoding_scale"),
    "classical": ("hidden_units",),
}


def _validate_config(cfg: dict) -> None:
    """Fail clearly when a required key is missing or inconsistent."""
    for section, keys in REQUIRED_KEYS.items():
        if section not in cfg:
            raise KeyError(f"Config is missing required section '{section}'")
        for key in keys:
            if key not in cfg[section]:
                raise KeyError(f"Config is missing required key '{section}.{key}'")
    backend = cfg["model"]["backend"]
    if backend not in BACKEND_MODEL_KEYS:
        raise ValueError(
            f"model.backend must be one of {tuple(BACKEND_MODEL_KEYS)}, got '{backend}'"
        )
    for key in BACKEND_MODEL_KEYS[backend]:
        if key not in cfg["model"]:
            raise KeyError(
                f"Config is missing required key 'model.{key}' for backend '{backend}'"
            )
    if backend == "classical" and cfg["training"]["optimizer"] == "fqngd":
        raise ValueError(
            "fqngd needs the quantum geometric tensor of a circuit; the classical "
            "control supports sgd, adagrad and adam only"
        )
    if backend == "merlin" and "metric_batch_size" not in cfg["natural_gradient"]:
        raise KeyError(
            "Config is missing required key 'natural_gradient.metric_batch_size'"
        )
    if "seed" not in cfg:
        raise KeyError("Config is missing required key 'seed'")
    if cfg["training"]["optimizer"] not in OPTIMIZERS:
        raise ValueError(
            f"training.optimizer must be one of {OPTIMIZERS}, got '{cfg['training']['optimizer']}'"
        )
    if cfg["federated"]["partition"] != "iid":
        raise ValueError(
            "Only federated.partition 'iid' is implemented (the paper's equal-size clients)"
        )


def _simulation_dtype(cfg: dict) -> torch.dtype:
    dtype = dtype_torch(cfg.get("dtype"))
    if dtype is None:
        raise ValueError("Config 'dtype' must be float32 or float64 for the simulator")
    return dtype


def _build_model(cfg: dict, task):
    """Construct the VQC named by ``model.backend`` and check the input width."""
    model_cfg = cfg["model"]
    backend = model_cfg["backend"]
    if backend == "classical":
        return ClassicalMLP(
            num_features=task.num_features,
            hidden_units=int(model_cfg["hidden_units"]),
            num_classes=task.num_classes,
            readout_scale=float(model_cfg["readout_scale"]),
            dtype=_simulation_dtype(cfg),
            device=cfg["device"],
        )
    width_key = "num_qubits" if backend == "gate" else "n_modes"
    if task.num_features != int(model_cfg[width_key]):
        raise ValueError(
            f"dataset reduction yields {task.num_features} features but model.{width_key} "
            f"is {model_cfg[width_key]}; the encoding needs one feature per qubit or mode"
        )
    if backend == "gate":
        return VQCSimulator(
            num_qubits=int(model_cfg["num_qubits"]),
            num_layers=int(model_cfg["num_layers"]),
            num_classes=task.num_classes,
            readout_scale=float(model_cfg["readout_scale"]),
            dtype=_simulation_dtype(cfg),
            device=cfg["device"],
        )
    return MerlinVQC(
        n_modes=int(model_cfg["n_modes"]),
        n_photons=int(model_cfg["n_photons"]),
        num_classes=task.num_classes,
        readout_scale=float(model_cfg["readout_scale"]),
        dtype=_simulation_dtype(cfg),
        device=cfg["device"],
        encoding_scale=float(model_cfg["encoding_scale"]),
        metric_batch_size=int(cfg["natural_gradient"]["metric_batch_size"]),
        metric_seed=int(cfg["seed"]),
    )


def _initial_status(cfg: dict, run_dir: Path) -> dict:
    # The optional "sweep" section is written by utils/run_sweep.py so a sweep
    # coordinator and its runs agree on identifiers (logging contract).
    sweep = cfg.get("sweep") or {}
    uses_validation = float(cfg["dataset"]["validation_fraction"]) > 0
    return {
        "schema_version": SCHEMA_VERSION,
        "run_id": sweep.get("run_id", run_dir.name),
        "sweep_id": sweep.get("sweep_id"),
        "candidate": sweep.get("candidate"),
        "seed": cfg["seed"],
        "repetition": sweep.get("repetition", 0),
        "status": "RUNNING",
        "started_at": utc_now(),
        "completed_at": None,
        "code": git_state(PROJECT_DIR),
        "dataset": {
            "name": cfg["dataset"].get("name", "mnist"),
            "splits": {
                "train": "MNIST train pool for the selected digits minus validation, split IID across clients",
                "validation": f"{cfg['dataset']['validation_fraction']} of the train pool",
                "test": "MNIST test split for the selected digits",
            },
            "preprocessing": None,
            "subset": f"digits {cfg['dataset']['classes']}",
        },
        "selection": {
            "name": "validation accuracy at the final step"
            if uses_validation
            else "none (fixed schedule; final-step parameters evaluated)",
            "direction": "maximize",
            "split": "validation" if uses_validation else "test",
            "checkpoint": "final step",
        },
        "log_path": "run.log",
        "config_path": "config_snapshot.json",
        "config_sha256": None,
        "metrics_path": "metrics.json",
        "metrics_sha256": None,
        "error": None,
    }


def train_and_evaluate(cfg, run_dir: Path) -> None:
    """Train one federated run and write the run artifacts.

    Parameters
    ----------
    cfg : dict
        Resolved configuration (defaults, overlay and CLI flags applied).
    run_dir : pathlib.Path
        Timestamped output directory created by the shared runtime; it already
        holds ``config_snapshot.json``.

    Raises
    ------
    KeyError
        If a required config key is missing.
    FileNotFoundError
        If the config snapshot or the MNIST archives are missing.
    ValueError
        If a config value is invalid.
    """
    run_dir = Path(run_dir)
    configure_logging(run_dir / "run.log")
    snapshot_path = run_dir / "config_snapshot.json"
    if not snapshot_path.is_file():
        raise FileNotFoundError(f"Expected runtime config snapshot at {snapshot_path}")
    _validate_config(cfg)

    status = _initial_status(cfg, run_dir)
    status["config_sha256"] = sha256(snapshot_path)
    write_json(run_dir / "run_status.json", status)
    logger.info("RUN_STARTED | run_id=%s | seed=%s", status["run_id"], cfg["seed"])
    try:
        seed = int(cfg["seed"])
        task = build_task(cfg, seed)
        status["dataset"]["preprocessing"] = task.description["preprocessing"]
        write_json(run_dir / "run_status.json", status)
        logger.info("DATASET_READY | counts=%s", task.description["used_counts"])
        model = _build_model(cfg, task)
        outcome = train_federated(cfg, task, model, seed)

        metrics = {
            "seed": seed,
            "optimizer": cfg["training"]["optimizer"],
            "lr": cfg["training"]["lr"],
            "steps": cfg["training"]["steps"],
            "classes": task.description["classes"],
            "dataset_counts": task.description["used_counts"],
            "client_sizes": task.description["client_sizes"],
            "final": outcome["final"],
            "cost_curve": outcome["cost_curve"],
            "evaluations": outcome["evaluations"],
            "steps_to_cost_target": outcome["steps_to_cost_target"],
            "resources": outcome["resources"],
            "seconds": outcome["seconds"],
            "backend": cfg["model"]["backend"],
        }
        if cfg["model"]["backend"] == "merlin":
            metrics["photonic"] = model.hardware_report()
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
            "RUN_COMPLETED | run_id=%s | final_test_accuracy=%.6f | final_train_cost=%.6f",
            status["run_id"],
            outcome["final"]["test"]["accuracy"],
            outcome["final"]["train"]["cost"],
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
