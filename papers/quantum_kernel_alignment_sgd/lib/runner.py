"""Runtime entry point for the Pegasos QKA reproduction (arXiv:2304.09899).

One run executes every variant of one config over every seed and writes:

- ``run.log``: lifecycle and progress records;
- ``run_status.json``: structured run status (experiment-logging contract);
- ``config_snapshot.json``: resolved configuration;
- ``metrics.json``: per-seed metrics and aggregates of every variant, plus
  ``photonic_setup`` for the MerLin adaptation;
- ``trajectories.npz``: per-step arrays, keyed
  ``<variant>/seed_<seed>/<array>`` (absent for the classical baseline).
"""

from __future__ import annotations

import copy
import json
import logging
from pathlib import Path

import numpy as np

from runtime_lib.config import deep_update
from runtime_lib.dtypes import coerce_dtype_spec

from .classical import run_rbf_svm
from .data import CovariantStream, load_splits
from .dual_alignment import DualAlignmentSettings, run_dual_alignment
from .experiment_logging import (
    configure_logging,
    git_state,
    sha256,
    utc_now,
    write_json,
)
from .feature_map import CovariantFeatureMap
from .kernels import FidelityKernel
from .metrics import aggregate_over_seeds, summarize_trajectory
from .pegasos import PegasosQKA, PegasosSettings, run_pegasos_qka

logger = logging.getLogger(__name__)

METHODS = ("pegasos_qka", "dual_qka", "rbf_svm", "shift_rule_gradient_error")
THETA_GRADIENT_ESTIMATORS = ("spsa", "photonic_shift_general", "photonic_shift_reduced")
FEATURE_MAP_KINDS = ("covariant_qubit", "covariant_photonic_merlin")
_PAPER_DIR = Path(__file__).resolve().parents[1]
_LOG_LEVELS = {
    "debug": logging.DEBUG,
    "info": logging.INFO,
    "warning": logging.WARNING,
    "error": logging.ERROR,
    "critical": logging.CRITICAL,
}


def _build_kernel(cfg: dict, shot_rng: np.random.Generator) -> FidelityKernel:
    feature_map_cfg = cfg["feature_map"]
    kind = feature_map_cfg["kind"]
    if kind not in FEATURE_MAP_KINDS:
        raise ValueError(
            f"Unknown feature_map.kind {kind!r}; expected one of {FEATURE_MAP_KINDS}"
        )
    real_dtype = coerce_dtype_spec(cfg["dtype"]).torch
    if kind == "covariant_photonic_merlin":
        # MerLin adaptation: mode pairs are independent, so the qubit entangler
        # settings must be explicitly empty rather than silently ignored.
        if feature_map_cfg["entangler_map"] or feature_map_cfg["entangler_gate"]:
            raise ValueError(
                "covariant_photonic_merlin has no entangler: set "
                "feature_map.entangler_map to [] and entangler_gate to null"
            )
        # Imported here so that the original method does not depend on MerLin.
        from .photonic_kernel_merlin import (
            PhotonicCovariantFeatureMap,
            PhotonicFidelityKernel,
        )

        return PhotonicFidelityKernel(
            PhotonicCovariantFeatureMap(
                num_pairs=cfg["dataset"]["num_qubits"],
                device=cfg["device"],
                real_dtype=real_dtype,
            ),
            shots=cfg["kernel"]["shots"],
            fidelity_decay=cfg["kernel"]["fidelity_decay"],
            shot_rng=shot_rng,
        )
    feature_map = CovariantFeatureMap(
        num_qubits=cfg["dataset"]["num_qubits"],
        entangler_map=feature_map_cfg["entangler_map"],
        entangler_gate=feature_map_cfg["entangler_gate"],
        device=cfg["device"],
        real_dtype=real_dtype,
    )
    return FidelityKernel(
        feature_map,
        shots=cfg["kernel"]["shots"],
        fidelity_decay=cfg["kernel"]["fidelity_decay"],
        shot_rng=shot_rng,
    )


def _build_pegasos_model(
    cfg: dict, kernel: FidelityKernel, spsa_rng, gradient_shot_rng
) -> PegasosQKA:
    """Return the Pegasos QKA model with the configured ``theta`` estimator."""
    gradient_cfg = cfg["theta_gradient"]
    estimator = gradient_cfg["estimator"]
    shots_per_circuit = gradient_cfg["shots_per_circuit"]
    settings = PegasosSettings(**cfg["pegasos"])
    if estimator not in THETA_GRADIENT_ESTIMATORS:
        raise ValueError(
            f"Unknown theta_gradient.estimator {estimator!r}; expected one of "
            f"{THETA_GRADIENT_ESTIMATORS}"
        )
    if estimator == "spsa":
        # SPSA differentiates kernel values, whose shots are kernel.shots.
        if shots_per_circuit is not None:
            raise ValueError(
                "theta_gradient.shots_per_circuit must be null with the spsa "
                "estimator; its shots are kernel.shots"
            )
        return PegasosQKA(kernel, settings, spsa_rng)
    if cfg["feature_map"]["kind"] != "covariant_photonic_merlin":
        raise ValueError(
            f"theta_gradient.estimator {estimator!r} requires feature_map.kind "
            "'covariant_photonic_merlin'"
        )
    # Extension, not the paper's method. Imported here so that the original
    # method does not depend on MerLin.
    from .photonic_shift_rule import SHIFT_RULES, ShiftRulePegasosQKA

    return ShiftRulePegasosQKA(
        kernel,
        settings,
        spsa_rng,
        SHIFT_RULES[estimator],
        shots_per_circuit,
        gradient_shot_rng,
    )


def _run_gradient_error(cfg: dict, splits: dict, seed: int) -> dict:
    """Measure the error of the ``dK/dtheta`` estimators for one seed."""
    if cfg["feature_map"]["kind"] != "covariant_photonic_merlin":
        raise ValueError(
            "shift_rule_gradient_error requires feature_map.kind "
            "'covariant_photonic_merlin'"
        )
    if cfg["kernel"]["shots"] is not None:
        raise ValueError(
            "shift_rule_gradient_error sets its own shot budgets "
            "(gradient_error.total_shots); kernel.shots must be null"
        )
    from .photonic_shift_rule import GradientErrorSettings, measure_gradient_error

    return measure_gradient_error(
        _build_kernel(cfg, None),
        splits["train"],
        GradientErrorSettings(**cfg["gradient_error"]),
        np.random.default_rng(seed),
    )


def _run_one_seed(cfg: dict, splits: dict, seed: int, run_label: str):
    """Run one variant with one seed; return ``(metrics, trajectory or None)``."""
    method = cfg["experiment"]["method"]
    if method == "rbf_svm":
        return run_rbf_svm(cfg["rbf_svm"], splits["train"], splits["test"], seed), None
    if method == "shift_rule_gradient_error":
        return _run_gradient_error(cfg, splits, seed), None

    # Independent streams, so that variants sharing a seed see the same samples.
    # The fourth stream (shots of shift-rule circuits) leaves the first three
    # unchanged, so runs with the SPSA estimator are bit-identical to before.
    sample_seed, spsa_seed, shot_seed, gradient_shot_seed = np.random.SeedSequence(
        seed
    ).spawn(4)
    kernel = _build_kernel(cfg, np.random.default_rng(shot_seed))
    spsa_rng = np.random.default_rng(spsa_seed)
    evaluation_splits = {
        name: splits[name] for name in cfg["experiment"]["evaluation_splits"]
    }
    for name, split in evaluation_splits.items():
        if len(split) == 0:
            raise ValueError(f"Evaluation split {name!r} is empty")
    log_every_steps = cfg["logging"]["log_every_steps"]

    if method == "pegasos_qka":
        trajectory = run_pegasos_qka(
            _build_pegasos_model(
                cfg, kernel, spsa_rng, np.random.default_rng(gradient_shot_seed)
            ),
            CovariantStream(
                splits["train"],
                cfg["dataset"]["drift"],
                np.random.default_rng(sample_seed),
            ),
            evaluation_splits,
            cfg["dataset"]["evaluation_structure"],
            log_every_steps,
            run_label,
        )
    else:
        if cfg["dataset"]["drift"]["period"] is not None:
            raise ValueError("dual_qka supports stationary data only")
        if cfg["theta_gradient"]["estimator"] != "spsa":
            raise ValueError("dual_qka supports the spsa estimator only")
        trajectory = run_dual_alignment(
            kernel,
            DualAlignmentSettings(**cfg["dual_alignment"]),
            splits["train"],
            evaluation_splits,
            spsa_rng,
            log_every_steps,
            run_label,
        )
    metrics = summarize_trajectory(trajectory, cfg["metrics"]["rolling_window"])
    metrics["evaluation_kernel_evaluations"] = kernel.evaluations["evaluation"]
    return metrics, trajectory


def _select_variant(selection_cfg: dict, variant_results: dict) -> str:
    """Return the variant with the best mean selection metric (first on ties)."""
    metric = selection_cfg["metric"]
    sign = {"maximize": 1.0, "minimize": -1.0}[selection_cfg["direction"]]
    scores = {
        name: sign * result["aggregate"][metric]["mean"]
        for name, result in variant_results.items()
    }
    return max(scores, key=scores.get)


def _run_experiment(cfg: dict, run_dir: Path, status: dict) -> None:
    experiment_cfg = cfg["experiment"]
    method = experiment_cfg["method"]
    if method not in METHODS:
        raise ValueError(f"Unknown method {method!r}; expected one of {METHODS}")
    seeds = experiment_cfg["seeds"]
    if seeds is None:
        seeds = [cfg["seed"]]
    variants = cfg["variants"]
    variant_names = [variant["name"] for variant in variants]
    if len(set(variant_names)) != len(variant_names):
        raise ValueError(f"Variant names must be unique, got {variant_names}")

    base_splits = load_splits(cfg)
    status["dataset"]["splits"] = {
        name: len(split) for name, split in base_splits.items()
    }
    logger.info(
        "DATASET_READY | file=%s | qubits=%d | train=%d | validation=%d | test=%d",
        cfg["dataset"]["file"],
        cfg["dataset"]["num_qubits"],
        len(base_splits["train"]),
        len(base_splits["validation"]),
        len(base_splits["test"]),
    )
    logger.info(
        "TRAINING_STARTED | experiment=%s | method=%s | variants=%d | seeds=%s",
        experiment_cfg["name"],
        method,
        len(variants),
        seeds,
    )

    variant_results: dict[str, dict] = {}
    trajectories: dict[str, np.ndarray] = {}
    for variant in variants:
        variant_cfg = deep_update(copy.deepcopy(cfg), variant["overrides"])
        splits = load_splits(variant_cfg)
        per_seed = []
        for seed in seeds:
            run_label = f"variant={variant['name']} seed={seed}"
            metrics, trajectory = _run_one_seed(variant_cfg, splits, seed, run_label)
            per_seed.append({"seed": seed, **metrics})
            if trajectory is not None:
                for array_name, array in trajectory.items():
                    key = f"{variant['name']}/seed_{seed}/{array_name}"
                    trajectories[key] = array
            logger.info(
                "TRAIN_SEED_COMPLETED | %s | %s", run_label, json.dumps(metrics)
            )
        aggregate = aggregate_over_seeds(per_seed)
        variant_results[variant["name"]] = {
            "overrides": variant["overrides"],
            "split_sizes": {name: len(split) for name, split in splits.items()},
            "per_seed": per_seed,
            "aggregate": aggregate,
        }
        logger.info(
            "EVALUATION_COMPLETED | variant=%s | seeds=%d | aggregate=%s",
            variant["name"],
            len(seeds),
            json.dumps(aggregate),
        )

    selected_variant = None
    if cfg["selection"] is not None:
        selected_variant = _select_variant(cfg["selection"], variant_results)
        logger.info(
            "SELECTION_COMPLETED | metric=%s | split=%s | selected=%s",
            cfg["selection"]["metric"],
            cfg["selection"]["split"],
            selected_variant,
        )

    metrics_document = {
        "experiment": experiment_cfg["name"],
        "method": method,
        "seeds": seeds,
        "selected_variant": selected_variant,
        "variants": variant_results,
    }
    if cfg["feature_map"]["kind"] == "covariant_photonic_merlin":
        # Hardware-aware fields of the MerLin adaptation; variants only change
        # the shot count, which each variant's overrides record.
        photonic_kernel = _build_kernel(cfg, np.random.default_rng(0))
        metrics_document["photonic_setup"] = (
            photonic_kernel.feature_map.hardware_description(cfg["kernel"]["shots"])
        )
    if trajectories:
        np.savez_compressed(run_dir / "trajectories.npz", **trajectories)
        metrics_document["trajectories_path"] = "trajectories.npz"
        logger.info("ARTIFACT_WRITTEN | path=trajectories.npz")
    write_json(run_dir / "metrics.json", metrics_document)
    logger.info("METRICS_WRITTEN | path=metrics.json")


def train_and_evaluate(cfg, run_dir: Path) -> None:
    """Run one configured experiment and write its artifacts to ``run_dir``.

    Parameters
    ----------
    cfg : dict
        Resolved experiment configuration (see ``configs/defaults.json``).
    run_dir : pathlib.Path
        Timestamped output directory created by the shared runtime.

    Raises
    ------
    Exception
        Any failure is recorded in ``run_status.json`` and ``run.log`` and
        re-raised.
    """
    run_dir = Path(run_dir)
    configure_logging(
        run_dir / "run.log", level=_LOG_LEVELS[cfg["logging"]["level"].lower()]
    )
    # The shared runtime writes the snapshot; a direct call (tests) does not.
    config_path = run_dir / "config_snapshot.json"
    if not config_path.exists():
        config_path.write_text(json.dumps(cfg, indent=2, default=str), encoding="utf-8")

    selection_cfg = cfg["selection"]
    status = {
        "schema_version": 1,
        "run_id": run_dir.name,
        "sweep_id": None,
        "candidate": {"variants": [variant["name"] for variant in cfg["variants"]]},
        "seed": cfg["seed"],
        "repetition": None,
        "status": "RUNNING",
        "started_at": utc_now(),
        "completed_at": None,
        "code": git_state(_PAPER_DIR),
        "dataset": {
            "name": cfg["dataset"]["file"],
            "splits": None,
            "preprocessing": (
                f"drop_first_row={cfg['dataset']['drop_first_row']}; no scaling"
            ),
            "subset": (
                f"train_size={cfg['dataset']['train_size']}, "
                f"test_size={cfg['dataset']['test_size']}"
            ),
        },
        "selection": {
            "name": selection_cfg["metric"] if selection_cfg else "none",
            "direction": selection_cfg["direction"] if selection_cfg else "maximize",
            "split": selection_cfg["split"] if selection_cfg else "none",
            "checkpoint": "last step",
        },
        "log_path": "run.log",
        "config_path": "config_snapshot.json",
        "config_sha256": sha256(config_path),
        "metrics_path": "metrics.json",
        "metrics_sha256": None,
        "error": None,
    }
    status_path = run_dir / "run_status.json"
    write_json(status_path, status)
    logger.info("RUN_STARTED | run_id=%s | seed=%s", status["run_id"], cfg["seed"])
    try:
        _run_experiment(cfg, run_dir, status)
    except Exception as exc:
        status.update(
            status="FAILED",
            completed_at=utc_now(),
            error={"type": type(exc).__name__, "message": str(exc)},
        )
        write_json(status_path, status)
        logger.exception("RUN_FAILED | run_id=%s", status["run_id"])
        raise
    status.update(
        status="COMPLETED",
        completed_at=utc_now(),
        metrics_sha256=sha256(run_dir / "metrics.json"),
    )
    write_json(status_path, status)
    logger.info("RUN_COMPLETED | run_id=%s", status["run_id"])
