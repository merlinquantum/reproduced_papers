"""Runtime entry point for the quantum data re-uploading reproduction.

One run trains one candidate: a task, a number of layers ``L`` and a seed. Sweeps
over ``L`` and seeds launch one run per candidate (Phase 3) so every candidate has
its own ``run.log``, ``run_status.json`` and ``metrics.json``.

Artifacts written to the run directory
--------------------------------------
``config_snapshot.json``
    Resolved configuration (written by the shared runtime).
``run.log``
    Lifecycle, per-epoch and evaluation records (``experiment-logging`` contract).
``run_status.json``
    Structured run state with provenance and a terminal status.
``metrics.json``
    Per-epoch curves and selection-rule results; the source of every reported
    number.
``predictions.npz``
    Final-epoch outputs on the evaluated inputs, for histogram figures.
"""

from __future__ import annotations

import json
import logging
import math
import time
from pathlib import Path

import numpy as np
import torch

from .data import (
    CLASSIFICATION_TASKS,
    POLYNOMIAL_TARGETS,
    REGRESSION_TASKS,
    build_dataloader,
    generate_split,
    real_dtype_from_config,
)
from .experiment_logging import (
    configure_logging,
    git_state,
    sha256,
    utc_now,
    write_json,
)
from .models import build_model
from .training import (
    SELECTION_RULES,
    select_epochs,
    train_classifier,
    train_regression,
)

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 1
REPO_ROOT = Path(__file__).resolve().parents[3]

_REQUIRED_KEYS = {
    "<root>": ("seed", "dtype", "device", "dataset", "model", "training"),
    "dataset": ("task", "batch_size"),
    "experiment": ("repetition", "sweep_id"),
    "logging": ("level",),
}
_MODELS_FOR_TASK = dict.fromkeys(CLASSIFICATION_TASKS, ("full_reupload",))
_MODELS_FOR_TASK.update(dict.fromkeys(REGRESSION_TASKS, ("restricted_su2_cnot",)))
_MODELS_FOR_TASK["purity_regression"] = ("full_reupload",)
# The classical comparison model (Phase 5 control) runs on every classification task.
for _task in CLASSIFICATION_TASKS:
    _MODELS_FOR_TASK[_task] += ("classical_mlp",)
# The MerLin dual-rail adaptation takes pure single-qubit inputs only.
for _bloch_task in ("bloch_abs_z", "bloch_upper_middle_lower"):
    _MODELS_FOR_TASK[_bloch_task] += ("merlin_dual_rail",)


def _validate_config(cfg: dict) -> None:
    for section, keys in _REQUIRED_KEYS.items():
        node = cfg if section == "<root>" else cfg.get(section)
        if node is None:
            raise KeyError(f"Config is missing required section '{section}'.")
        missing = [key for key in keys if key not in node]
        if missing:
            raise KeyError(f"Config section '{section}' is missing keys: {missing}")
    task = cfg["dataset"]["task"]
    if task in CLASSIFICATION_TASKS:
        if "evaluation" not in cfg or "output_threshold" not in cfg["evaluation"]:
            raise KeyError("Config key 'evaluation.output_threshold' is required.")
    elif task not in REGRESSION_TASKS:
        raise ValueError(f"Unknown task {task!r}.")
    allowed_models = _MODELS_FOR_TASK[task]
    if cfg["model"].get("name") not in allowed_models:
        raise ValueError(
            f"Task {task!r} needs model in {allowed_models}, got "
            f"{cfg['model'].get('name')!r}."
        )
    if task == "polynomial":
        target = cfg["dataset"].get("target")
        if target not in POLYNOMIAL_TARGETS:
            raise ValueError(f"Unknown polynomial target {target!r}.")


def _selection_record(cfg: dict) -> dict:
    if cfg["dataset"]["task"] in REGRESSION_TASKS:
        return {
            "name": "lowest_training_loss",
            "direction": "minimize",
            "split": "train",
            "checkpoint": "epoch of lowest training loss",
        }
    return {
        "name": "best_validation",
        "direction": "maximize",
        "split": "validation",
        "checkpoint": "epoch of highest validation accuracy (ties: earliest)",
    }


def _dataset_record(cfg: dict) -> dict:
    dataset = cfg["dataset"]
    if dataset["task"] == "purity_regression":
        splits = {"train": int(dataset["train_size"])}
    elif dataset["task"] in REGRESSION_TASKS:
        splits = {"train": int(dataset["grid_points"])}
    else:
        splits = {
            "train": int(dataset["train_size"]),
            "validation": int(dataset["val_size"]),
            "test": int(dataset["test_size"]),
        }
    return {
        "name": dataset["task"],
        "splits": splits,
        "preprocessing": "none; states are generated analytically",
        "subset": None,
    }


def _initial_status(cfg: dict, run_dir: Path) -> dict:
    return {
        "schema_version": SCHEMA_VERSION,
        "run_id": run_dir.name,
        "sweep_id": cfg["experiment"]["sweep_id"],
        "candidate": {
            "task": cfg["dataset"]["task"],
            "layers": int(cfg["model"]["layers"]),
            "initial_state": cfg["model"]["initial_state"],
            "lr": float(cfg["training"]["lr"]),
        },
        "seed": cfg["seed"],
        "repetition": cfg["experiment"]["repetition"],
        "status": "RUNNING",
        "started_at": utc_now(),
        "completed_at": None,
        "code": git_state(REPO_ROOT),
        "dataset": _dataset_record(cfg),
        "selection": _selection_record(cfg),
        "log_path": "run.log",
        "config_path": "config_snapshot.json",
        "config_sha256": sha256(run_dir / "config_snapshot.json"),
        "metrics_path": "metrics.json",
        "metrics_sha256": None,
        "error": None,
    }


def _full_batch(cfg: dict, split: str, device: torch.device):
    batches = list(build_dataloader(cfg, split))
    inputs = torch.cat([batch[0] for batch in batches]).to(device)
    labels = torch.cat([batch[1] for batch in batches]).to(device)
    return inputs, labels


def _require_finite(name: str, values: list[float]) -> None:
    if not all(math.isfinite(value) for value in values):
        raise FloatingPointError(f"Non-finite value in {name}.")


def _run_classification(cfg: dict, run_dir: Path, device, dtype) -> dict:
    threshold = float(cfg["evaluation"]["output_threshold"])
    splits = {
        split: _full_batch(cfg, split, device)
        for split in ("train", "validation", "test")
    }
    logger.info(
        "DATASET_READY | task=%s | train=%d | validation=%d | test=%d | "
        "positive_rate_train=%.4f | positive_rate_test=%.4f",
        cfg["dataset"]["task"],
        len(splits["train"][1]),
        len(splits["validation"][1]),
        len(splits["test"][1]),
        splits["train"][1].mean().item(),
        splits["test"][1].mean().item(),
    )
    # Initialization uses the global generator; data splits use their own.
    torch.manual_seed(int(cfg["seed"]))
    model = build_model(cfg, splits["train"][0].shape[-1], dtype).to(device)
    started = time.perf_counter()
    history = train_classifier(model, splits, cfg["training"], threshold)
    wall_seconds = time.perf_counter() - started
    for name, values in history.items():
        _require_finite(name, values)

    logger.info("EVALUATION_STARTED | rules=%s", ",".join(SELECTION_RULES))
    selections = select_epochs(history)
    for rule, record in selections.items():
        logger.info(
            "EVALUATION_COMPLETED | split=test | rule=%s | epoch=%d | accuracy=%.4f "
            "| validation_accuracy=%.4f",
            rule,
            record["epoch"],
            record["test_accuracy"],
            record["validation_accuracy"],
        )

    with torch.no_grad():
        test_outputs = model(splits["test"][0]).cpu().numpy()
    test_split = generate_split(cfg, "test")
    np.savez(
        run_dir / "predictions.npz",
        test_outputs=test_outputs,
        test_labels=test_split.labels.numpy(),
        test_metric=test_split.metric.numpy(),
        output_threshold=threshold,
    )
    logger.info("ARTIFACT_WRITTEN | path=predictions.npz")
    photonic = {}
    if hasattr(model, "photonic_record"):
        with torch.no_grad():
            success = model.success_probability(splits["test"][0]).cpu()
        photonic["photonic"] = {
            **model.photonic_record(),
            "test_success_probability": {
                "mean": float(success.mean()),
                "min": float(success.min()),
                "max": float(success.max()),
            },
        }
        logger.info(
            "PHOTONIC_RECORD | photons=%d | modes=%d | mean_success_probability=%.4f",
            model.n_photons,
            model.n_modes,
            float(success.mean()),
        )
    return {
        **photonic,
        "kind": "classification",
        "model": _model_record(cfg, model),
        "training": _training_record(cfg, wall_seconds),
        "output_threshold": threshold,
        "selection_rules": selections,
        "curves": history,
    }


def _polynomial_least_squares_mse(
    lambdas: torch.Tensor, targets: torch.Tensor, degree: int
) -> float:
    grid = lambdas.numpy().astype(np.float64)
    values = targets.numpy().astype(np.float64)
    fitted = np.polyval(np.polyfit(grid, values, degree), grid)
    return float(np.mean((fitted - values) ** 2))


def _run_regression(cfg: dict, run_dir: Path, device, dtype) -> dict:
    lambdas, targets = _full_batch(cfg, "train", device)
    logger.info(
        "DATASET_READY | task=polynomial | target=%s | grid_points=%d",
        cfg["dataset"]["target"],
        len(targets),
    )
    torch.manual_seed(int(cfg["seed"]))
    model = build_model(cfg, None, dtype).to(device)
    started = time.perf_counter()
    result = train_regression(model, lambdas, targets, cfg["training"])
    wall_seconds = time.perf_counter() - started
    _require_finite("loss", result["loss"])

    degree = int(cfg["model"]["layers"])
    cpu_targets = targets.cpu()
    final_mse = float(torch.mean((result["final_predictions"] - cpu_targets) ** 2))
    best_mse = float(torch.mean((result["best_predictions"] - cpu_targets) ** 2))
    ceiling = _polynomial_least_squares_mse(lambdas.cpu(), cpu_targets, degree)
    logger.info("EVALUATION_STARTED | split=train | degree=%d", degree)
    logger.info(
        "EVALUATION_COMPLETED | split=train | final_mse=%.8g | best_mse=%.8g | "
        "best_epoch=%d | degree_%d_least_squares_mse=%.8g",
        final_mse,
        best_mse,
        result["best_epoch"],
        degree,
        ceiling,
    )
    np.savez(
        run_dir / "predictions.npz",
        lambdas=lambdas.cpu().numpy(),
        targets=cpu_targets.numpy(),
        final_predictions=result["final_predictions"].numpy(),
        best_predictions=result["best_predictions"].numpy(),
    )
    logger.info("ARTIFACT_WRITTEN | path=predictions.npz")
    return {
        "kind": "regression",
        "model": _model_record(cfg, model),
        "training": _training_record(cfg, wall_seconds),
        "target": cfg["dataset"]["target"],
        "final_mse": final_mse,
        "best_epoch": result["best_epoch"],
        "best_mse": best_mse,
        "polynomial_degree": degree,
        "polynomial_least_squares_mse": ceiling,
        "curves": {"loss": result["loss"]},
    }


def _run_purity_regression(cfg: dict, run_dir: Path, device, dtype) -> dict:
    """Fit the continuous purity ``tr(rho^2)`` with the full re-uploading model.

    This is the representability probe for Observation 1: the lowest training MSE
    reachable at each depth, as a fraction of the target's variance. It measures
    fit on the training states only, not generalization.
    """
    states, targets = _full_batch(cfg, "train", device)
    cpu_targets = targets.cpu()
    variance = float(cpu_targets.var(unbiased=False))
    logger.info(
        "DATASET_READY | task=purity_regression | states=%d | target_variance=%.6g",
        len(targets),
        variance,
    )
    torch.manual_seed(int(cfg["seed"]))
    model = build_model(cfg, states.shape[-1], dtype).to(device)
    started = time.perf_counter()
    result = train_regression(model, states, targets, cfg["training"])
    wall_seconds = time.perf_counter() - started
    _require_finite("loss", result["loss"])

    final_mse = float(torch.mean((result["final_predictions"] - cpu_targets) ** 2))
    best_mse = float(torch.mean((result["best_predictions"] - cpu_targets) ** 2))
    logger.info("EVALUATION_STARTED | split=train | target=purity")
    logger.info(
        "EVALUATION_COMPLETED | split=train | final_mse=%.8g | best_mse=%.8g | "
        "best_epoch=%d | final_unexplained_variance_fraction=%.6g",
        final_mse,
        best_mse,
        result["best_epoch"],
        final_mse / variance,
    )
    np.savez(
        run_dir / "predictions.npz",
        targets=cpu_targets.numpy(),
        final_predictions=result["final_predictions"].numpy(),
        best_predictions=result["best_predictions"].numpy(),
    )
    logger.info("ARTIFACT_WRITTEN | path=predictions.npz")
    return {
        "kind": "regression",
        "model": _model_record(cfg, model),
        "training": _training_record(cfg, wall_seconds),
        "target": "purity",
        "final_mse": final_mse,
        "best_epoch": result["best_epoch"],
        "best_mse": best_mse,
        "target_variance": variance,
        "final_unexplained_variance_fraction": final_mse / variance,
        "best_unexplained_variance_fraction": best_mse / variance,
        "curves": {"loss": result["loss"]},
    }


def _model_record(cfg: dict, model: torch.nn.Module) -> dict:
    return {
        "name": cfg["model"]["name"],
        "layers": int(cfg["model"]["layers"]),
        "initial_state": cfg["model"]["initial_state"],
        "parameter_count": model.parameter_count(),
    }


def _training_record(cfg: dict, wall_seconds: float) -> dict:
    return {
        "optimizer": cfg["training"]["optimizer"],
        "lr": float(cfg["training"]["lr"]),
        "weight_decay": float(cfg["training"]["weight_decay"]),
        "loss": cfg["training"]["loss"],
        "epochs": int(cfg["training"]["epochs"]),
        "wall_seconds": wall_seconds,
    }


def train_and_evaluate(cfg, run_dir) -> None:
    """Train and evaluate one re-uploading candidate.

    Parameters
    ----------
    cfg : dict
        Resolved configuration (defaults, overlay, and CLI flags applied).
    run_dir : pathlib.Path
        Timestamped output directory created by the shared runtime.

    Raises
    ------
    KeyError
        If a required config key is missing.
    ValueError
        If the task, model or target is unknown or inconsistent.
    FloatingPointError
        If training produces a non-finite loss or accuracy.
    """
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    _validate_config(cfg)
    configure_logging(
        run_dir / "run.log",
        level=getattr(logging, str(cfg["logging"]["level"]).upper()),
    )
    snapshot_path = run_dir / "config_snapshot.json"
    if not snapshot_path.exists():
        write_json(snapshot_path, json.loads(json.dumps(cfg, default=str)))
    status = _initial_status(cfg, run_dir)
    write_json(run_dir / "run_status.json", status)
    logger.info(
        "RUN_STARTED | run_id=%s | seed=%s | task=%s | layers=%d",
        status["run_id"],
        cfg["seed"],
        cfg["dataset"]["task"],
        int(cfg["model"]["layers"]),
    )
    try:
        device = torch.device(cfg["device"])
        dtype = real_dtype_from_config(cfg)
        if cfg["dataset"]["task"] == "purity_regression":
            metrics = _run_purity_regression(cfg, run_dir, device, dtype)
        elif cfg["dataset"]["task"] in REGRESSION_TASKS:
            metrics = _run_regression(cfg, run_dir, device, dtype)
        else:
            metrics = _run_classification(cfg, run_dir, device, dtype)
        metrics = {
            "schema_version": SCHEMA_VERSION,
            "run_id": status["run_id"],
            "seed": cfg["seed"],
            "task": cfg["dataset"]["task"],
            **metrics,
        }
        write_json(run_dir / "metrics.json", metrics)
        logger.info("METRICS_WRITTEN | path=metrics.json")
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
