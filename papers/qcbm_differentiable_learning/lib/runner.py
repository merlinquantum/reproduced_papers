"""Runtime entry point: ``train_and_evaluate(cfg, run_dir)`` for the QCBM reproduction.

Experiment types (``cfg["experiment"]["type"]``):

* ``train_qcbm``: train a QCBM with Adam, L-BFGS-B, CMA-ES or SPSA (E2, E3, E4, E5, E8).
* ``train_baseline``: score a classical baseline with the same kernel and metrics (E9).
* ``gradient_check``: Eq. (2) estimator validity (E1).
* ``gradient_stats``: layerwise gradient statistics (E6).

Run artifacts (paths relative to the run directory): ``run.log``, ``run_status.json``,
``config_snapshot.json``, ``metrics.json`` and, depending on the experiment,
``losses.csv``, ``theta_final.npy``, ``probabilities_final.npy`` and ``structure.json``.
"""

from __future__ import annotations

import csv
import json
import logging
import time
from pathlib import Path

import numpy as np
import torch

from . import baselines
from .data import Target, build_dataloader, build_target, empirical_distribution
from .experiment_logging import (
    configure_logging,
    git_state,
    sha256,
    utc_now,
    write_json,
)
from .gradient_studies import run_gradient_check, run_gradient_stats
from .metrics import evaluate_distribution
from .mmd import MixtureOfGaussiansMMD
from .objective import QcbmObjective
from .optimizers import run_optimizer
from .photonic_qcbm import DualRailPhotonicCircuit
from .qcbm import QcbmCircuit
from .structure import build_cnot_pairs

logger = logging.getLogger(__name__)

STATUS_SCHEMA_VERSION = 1
_TRAINING_SELECTION = {
    "name": "final_mmd_to_training",
    "direction": "minimize",
    "split": "train",
    "checkpoint": "final",
}
_STUDY_SELECTION = {
    "name": "gradient_estimator_error",
    "direction": "minimize",
    "split": "none",
    "checkpoint": "final",
}


def _torch_dtype(dtype_field) -> torch.dtype:
    """Accept the runtime's ``DtypeSpec`` or a plain string such as ``float64``."""
    resolved = getattr(dtype_field, "torch", None)
    if resolved is not None:
        return resolved
    mapping = {"float32": torch.float32, "float64": torch.float64}
    if dtype_field in mapping:
        return mapping[dtype_field]
    raise ValueError(
        f"Unsupported dtype {dtype_field!r}: the statevector simulation needs float32 or float64"
    )


def _rngs(seed: int) -> dict[str, np.random.Generator]:
    """Independent, reproducible generators per purpose, derived from the run seed."""
    return {
        purpose: np.random.default_rng([seed, offset])
        for purpose, offset in (
            ("init", 11),
            ("structure", 12),
            ("measurement", 13),
            ("optimizer", 14),
            ("study", 15),
        )
    }


def _build_objective(
    cfg: dict, target: Target, rngs: dict
) -> tuple[QcbmObjective, QcbmCircuit | DualRailPhotonicCircuit, list[tuple[int, int]]]:
    kernel_cfg, model_cfg, training_cfg = cfg["kernel"], cfg["model"], cfg["training"]
    mmd = MixtureOfGaussiansMMD(
        target.num_qubits,
        kernel_cfg["bandwidths"],
        target.kernel_metric,
        kernel_cfg["normalization"],
    )
    if model_cfg["name"] == "dual_rail_photonic":
        # MerLin adaptation (Phase 4): no CNOT layout; depth is the number of interferometers.
        pairs = []
        circuit = DualRailPhotonicCircuit(
            target.num_qubits,
            model_cfg["depth"],
            dtype=_torch_dtype(cfg["dtype"]),
            device=cfg["device"],
        )
    elif model_cfg["name"] == "qcbm":
        # The Chow-Liu tree is built from the training data distribution (paper Sec. II A).
        pairs = build_cnot_pairs(
            model_cfg,
            cfg["dataset"],
            target.training_distribution,
            target.num_qubits,
            rngs["structure"],
        )
        circuit = QcbmCircuit(
            target.num_qubits,
            model_cfg["depth"],
            pairs,
            dtype=_torch_dtype(cfg["dtype"]),
            device=cfg["device"],
        )
    else:
        raise ValueError(f"Unknown model name {model_cfg['name']!r}")
    objective = QcbmObjective(
        circuit,
        mmd,
        target.training_distribution,
        training_cfg["measurement_batch_size"],
        rngs["measurement"],
    )
    return objective, circuit, pairs


def _entangler_label(cfg: dict) -> str:
    return (
        "none"
        if cfg["model"]["name"] == "dual_rail_photonic"
        else cfg["model"]["entangler"]
    )


def _photonic_report(
    circuit: DualRailPhotonicCircuit, theta: np.ndarray, cfg: dict
) -> dict:
    """Hardware-aware fields of a MerLin run (Phase 4 reporting contract)."""
    return {
        "computation_space": "DUAL_RAIL",
        "detector_model": "threshold (unbunched outcomes, dual-rail post-selection)",
        "num_photons": circuit.num_photons,
        "num_modes": circuit.num_modes,
        "input_state": circuit.input_state,
        "encoding": "none (generative model, no data input)",
        "measurement_strategy": "MeasurementStrategy.probs(DUAL_RAIL)",
        "postselection": "one photon per mode pair",
        "postselection_probability_final": circuit.postselection_probability(theta),
        "backend": "MerLin CPU simulator, analytic probabilities",
        "shots": "histogram of N draws from exact probabilities"
        if cfg["training"]["measurement_batch_size"]
        else "n/a (exact)",
        "gradient": "autograd (N=infinity) or sampled histogram times exact Jacobian",
    }


def _write_losses(run_dir: Path, history: list[dict]) -> None:
    path = run_dir / "losses.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["step", "loss_exact", "loss_sampled", "measurements"]
        )
        writer.writeheader()
        writer.writerows(history)
    logger.info("ARTIFACT_WRITTEN | path=%s", path.name)


def _extra_split_metrics(
    target: Target, model: np.ndarray, mmd: MixtureOfGaussiansMMD
) -> dict[str, float]:
    """MMD of the model to the held-out validation and test histograms (Gaussian mixture only)."""
    if target.name != "gaussian_mixture":
        return {}
    return {
        f"mmd_to_{split}": mmd.loss(
            model, empirical_distribution(target.splits[split], target.num_states)
        )
        for split in ("validation", "test")
    }


def _run_train_qcbm(
    cfg: dict, run_dir: Path, target: Target, rngs: dict, seed: int
) -> dict:
    training_cfg = cfg["training"]
    objective, circuit, pairs = _build_objective(cfg, target, rngs)
    write_json(
        run_dir / "structure.json",
        {
            "entangler": _entangler_label(cfg),
            "cnot_pairs": [list(map(int, pair)) for pair in pairs],
            "num_parameters": circuit.num_parameters,
        },
    )
    logger.info("ARTIFACT_WRITTEN | path=structure.json")
    theta0 = circuit.initial_parameters(rngs["init"], cfg["model"]["initialization"])
    history: list[dict] = []
    max_steps = training_cfg["max_steps"]

    def on_step(step: int, record: dict) -> None:
        history.append({"step": step, **record})
        logger.info(
            "TRAIN_STEP_COMPLETED | step=%d/%d | loss_exact=%.6e | loss_sampled=%s | measurements=%d",
            step,
            max_steps,
            record["loss_exact"],
            "none"
            if record["loss_sampled"] is None
            else f"{record['loss_sampled']:.6e}",
            record["measurements"],
        )

    logger.info(
        "TRAINING_STARTED | optimizer=%s | max_steps=%d | parameters=%d | n_measurements=%s | entangler=%s",
        training_cfg["optimizer"],
        max_steps,
        circuit.num_parameters,
        training_cfg["measurement_batch_size"] or "infinity",
        _entangler_label(cfg),
    )
    training_start = time.perf_counter()
    theta = run_optimizer(
        objective, theta0, training_cfg, on_step, seed, rngs["optimizer"]
    )
    training_seconds = time.perf_counter() - training_start
    _write_losses(run_dir, history)

    logger.info("EVALUATION_STARTED | split=train")
    final_distribution = objective.probabilities(theta)[0]
    final = evaluate_distribution(final_distribution, target, objective.mmd)
    final.update(_extra_split_metrics(target, final_distribution, objective.mmd))
    logger.info(
        "EVALUATION_COMPLETED | split=train | "
        + " | ".join(f"{key}={value:.6e}" for key, value in final.items())
    )
    np.save(run_dir / "theta_final.npy", theta)
    np.save(run_dir / "probabilities_final.npy", final_distribution)
    logger.info("ARTIFACT_WRITTEN | path=theta_final.npy")
    logger.info("ARTIFACT_WRITTEN | path=probabilities_final.npy")
    photonic_report = {}
    if isinstance(circuit, DualRailPhotonicCircuit):
        photonic_report = {"photonic": _photonic_report(circuit, theta, cfg)}
    return {
        **photonic_report,
        "optimizer": training_cfg["optimizer"],
        "measurement_batch_size": training_cfg["measurement_batch_size"] or "infinity",
        "training_wall_clock_seconds": training_seconds,
        "depth": circuit.depth,
        "num_parameters": circuit.num_parameters,
        "entangler": _entangler_label(cfg),
        "steps_completed": len(history),
        "total_measurements": history[-1]["measurements"] if history else 0,
        "initial_loss_exact": history[0]["loss_exact"] if history else None,
        "final": final,
        "loss_history_path": "losses.csv",
    }


def _run_train_baseline(cfg: dict, run_dir: Path, target: Target, seed: int) -> dict:
    baseline_cfg = cfg["baseline"]
    kernel_cfg = cfg["kernel"]
    mmd = MixtureOfGaussiansMMD(
        target.num_qubits,
        kernel_cfg["bandwidths"],
        target.kernel_metric,
        kernel_cfg["normalization"],
    )
    kind = baseline_cfg["type"]
    training_start = time.perf_counter()
    num_parameters = None
    if kind == "uniform":
        distribution = baselines.uniform_distribution(target.num_qubits)
        num_parameters = 0
    elif kind == "independent_marginal":
        distribution = baselines.independent_marginal_distribution(
            target.training_distribution, target.num_qubits
        )
        num_parameters = target.num_qubits
    elif kind == "rbm":
        steps = baseline_cfg["steps"]

        def on_step(step: int, record: dict) -> None:
            logger.info(
                "TRAIN_STEP_COMPLETED | step=%d/%d | negative_log_likelihood=%.6e",
                step,
                steps,
                record["negative_log_likelihood"],
            )

        logger.info(
            "TRAINING_STARTED | baseline=rbm | steps=%d | hidden_units=%d",
            steps,
            baseline_cfg["hidden_units"],
        )
        distribution = baselines.train_rbm(
            target.training_distribution, target.num_qubits, baseline_cfg, seed, on_step
        )
        num_parameters = (
            target.num_qubits * baseline_cfg["hidden_units"]
            + target.num_qubits
            + baseline_cfg["hidden_units"]
        )
    else:
        raise ValueError(f"Unknown baseline {kind!r}")
    training_seconds = time.perf_counter() - training_start
    logger.info("EVALUATION_STARTED | split=train | baseline=%s", kind)
    final = evaluate_distribution(distribution, target, mmd)
    final.update(_extra_split_metrics(target, distribution, mmd))
    metric_text = " | ".join(f"{key}={value:.6e}" for key, value in final.items())
    logger.info(
        "EVALUATION_COMPLETED | split=train | baseline=%s | %s", kind, metric_text
    )
    np.save(run_dir / "probabilities_final.npy", distribution)
    logger.info("ARTIFACT_WRITTEN | path=probabilities_final.npy")
    return {
        "baseline": kind,
        "num_parameters": num_parameters,
        "training_wall_clock_seconds": training_seconds,
        "final": final,
    }


def train_and_evaluate(cfg: dict, run_dir: Path) -> None:
    """Run one experiment and write its evidence into ``run_dir``.

    Parameters
    ----------
    cfg : dict
        Resolved configuration (defaults, overlay, CLI flags).
    run_dir : pathlib.Path
        Timestamped run directory created by the shared runtime.

    Raises
    ------
    Exception
        Any failure is recorded in ``run_status.json`` and ``run.log`` and re-raised.
    """
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    configure_logging(
        run_dir / "run.log",
        level=getattr(logging, str(cfg["logging"]["level"]).upper()),
    )
    config_path = run_dir / "config_snapshot.json"
    if not config_path.exists():
        config_path.write_text(json.dumps(cfg, indent=2, default=str), encoding="utf-8")

    seed = int(cfg["seed"])
    experiment = cfg["experiment"]
    # A sweep coordinator passes its identity (``--sweep-context`` JSON) so that the run
    # status matches the sweep ledger; a standalone run identifies itself by its directory.
    sweep_context = cfg.get("sweep")
    if isinstance(sweep_context, str):
        sweep_context = json.loads(sweep_context)
    run_id = sweep_context["run_id"] if sweep_context else run_dir.name
    status = {
        "schema_version": STATUS_SCHEMA_VERSION,
        "run_id": run_id,
        "sweep_id": sweep_context["sweep_id"] if sweep_context else None,
        "candidate": sweep_context["candidate"]
        if sweep_context
        else {
            "label": experiment["label"],
            "type": experiment["type"],
            "claims": experiment["claims"],
        },
        "seed": seed,
        "repetition": sweep_context["repetition"] if sweep_context else 0,
        "status": "RUNNING",
        "started_at": utc_now(),
        "completed_at": None,
        "code": git_state(Path(__file__).resolve().parent),
        "dataset": {
            "name": cfg["dataset"]["name"],
            "splits": {},
            "preprocessing": "none (synthetic target generated from the paper definition)",
            "subset": "full",
        },
        "selection": _STUDY_SELECTION
        if experiment["type"] in {"gradient_check", "gradient_stats"}
        else _TRAINING_SELECTION,
        "log_path": "run.log",
        "config_path": config_path.name,
        "config_sha256": sha256(config_path),
        "metrics_path": None,
        "metrics_sha256": None,
        "error": None,
    }
    status_path = run_dir / "run_status.json"
    write_json(status_path, status)
    logger.info(
        "RUN_STARTED | run_id=%s | seed=%d | experiment=%s",
        run_id,
        seed,
        experiment["label"],
    )
    try:
        target = build_target(cfg["dataset"])
        loader = build_dataloader(cfg, "train", target)
        status["dataset"]["splits"] = {
            split: int(len(indices)) for split, indices in target.splits.items()
        }
        write_json(status_path, status)
        logger.info(
            "DATASET_READY | name=%s | qubits=%d | train_samples=%d | batches=%d",
            target.name,
            target.num_qubits,
            len(target.splits["train"]),
            len(loader),
        )
        rngs = _rngs(seed)
        kind = experiment["type"]
        if kind == "train_qcbm":
            results = _run_train_qcbm(cfg, run_dir, target, rngs, seed)
        elif kind == "train_baseline":
            results = _run_train_baseline(cfg, run_dir, target, seed)
        elif kind in {"gradient_check", "gradient_stats"}:
            objective, circuit, pairs = _build_objective(cfg, target, rngs)
            logger.info(
                "EVALUATION_STARTED | study=%s | parameters=%d",
                kind,
                circuit.num_parameters,
            )
            study = (
                run_gradient_check if kind == "gradient_check" else run_gradient_stats
            )
            results = study(objective, cfg, rngs["study"])
            logger.info("EVALUATION_COMPLETED | study=%s", kind)
        else:
            raise ValueError(f"Unknown experiment type {kind!r}")

        metrics = {
            "experiment": experiment["label"],
            "claims": experiment["claims"],
            "seed": seed,
            **results,
        }
        metrics_path = run_dir / "metrics.json"
        write_json(metrics_path, metrics)
        logger.info("METRICS_WRITTEN | path=%s", metrics_path.name)
        status.update(
            status="COMPLETED",
            completed_at=utc_now(),
            metrics_path=metrics_path.name,
            metrics_sha256=sha256(metrics_path),
        )
        write_json(status_path, status)
        logger.info("RUN_COMPLETED | run_id=%s", run_id)
    except Exception as exc:
        status.update(
            status="FAILED",
            completed_at=utc_now(),
            error={"type": type(exc).__name__, "message": str(exc)},
        )
        write_json(status_path, status)
        logger.exception("RUN_FAILED | run_id=%s", run_id)
        raise
