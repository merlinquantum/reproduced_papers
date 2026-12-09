"""Runtime entry point for the QCS_quantum_sensing reproduction (arXiv:2507.15845).

Experiment types (``cfg["experiment"]["type"]``):

``qubit_classification``
    Train a qubit sensor (``model.sensor = "qcs"`` trained QSP sensor, or
    ``"qs_ramsey"`` fixed Ramsey sensor with a trained MLP) on a static-signal task
    at fixed ``L`` and ``S`` (``N = L * S`` sensing periods). Figs. 2, 3, 12, 13.
``ramsey_bayes_curve``
    Evaluation only: exact Bayes error of the paper's Ramsey QS on a 1D interval
    task for a list of ``N`` (Fig. 2 QS curve, authors' ``pErrQS``).

Artifacts written to ``run_dir`` (public reproduction contract):

- ``run.log``: lifecycle events of the experiment-logging contract.
- ``run_status.json``: structured run state (RUNNING -> COMPLETED | FAILED).
- ``config_snapshot.json``: resolved configuration (written by the runtime).
- ``metrics.json``: per-candidate accuracies and the two selection summaries
  (validation, primary; test, authors' procedure), or the Bayes curve.
- ``candidates.csv``: one row per (restart, round) candidate.
- ``selected_models.pt``: ``state_dict`` of the validation-selected candidates.
"""

from __future__ import annotations

import csv
import json
import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .bayes import bayes_error_binomial, ramsey_prob_one
from .count_bayes import bayes_decisions, count_patterns, expected_error
from .data import build_dataloader, load_task, tensors_for_split
from .experiment_logging import git_state, sha256, utc_now, write_json
from .qubit_sensors import build_sensor
from .tasks import TaskData
from .training import select_top_k, train_candidates

logger = logging.getLogger(__name__)

_REPO_ROOT = Path(__file__).resolve().parents[3]
_PAPER_DIR = Path(__file__).resolve().parents[1]
_SCHEMA_VERSION = 1
_EXPERIMENT_TYPES = (
    "qubit_classification",
    "ramsey_bayes_curve",
    "count_bayes_postprocessing",
)


def _json_default(value: Any) -> Any:
    if hasattr(value, "label"):  # runtime_lib DtypeSpec
        return value.label
    return str(value)


def _candidate_name(cfg: dict) -> str:
    experiment_type = cfg["experiment"]["type"]
    if experiment_type == "ramsey_bayes_curve":
        return "ramsey_bayes_curve"
    model = cfg["model"]
    return f"{model['sensor']}_{_register_label(model)}_L{model['num_layers']}_S{model['num_shots']}"


def _register_label(model_cfg: dict) -> str:
    """``M<qubits>`` for qubit sensors, ``m<modes>n<photons>`` for the MerLin adaptation."""
    if model_cfg["sensor"] == "merlin":
        return f"m{model_cfg['num_modes']}n{sum(model_cfg['input_state'])}"
    return f"M{model_cfg['num_qubits']}"


def _initial_status(cfg: dict, run_dir: Path) -> dict[str, Any]:
    run_cfg = cfg.get("run", {})
    return {
        "schema_version": _SCHEMA_VERSION,
        "run_id": run_dir.name,
        "sweep_id": run_cfg.get("sweep_id"),
        "candidate": run_cfg.get("candidate", _candidate_name(cfg)),
        "seed": cfg["seed"],
        "repetition": run_cfg.get("repetition", 0),
        "status": "RUNNING",
        "started_at": utc_now(),
        "completed_at": None,
        "code": git_state(_REPO_ROOT),
        "dataset": {
            "name": cfg["task"]["name"],
            "splits": None,
            "preprocessing": None,
            "subset": None,
        },
        "selection": {
            "name": "top_k_validation_accuracy",
            "direction": "maximize",
            "split": "validation",
            "checkpoint": "end of each training round; authors' test-ranked top-k reported separately",
        },
        "log_path": "run.log",
        "config_path": "config_snapshot.json",
        "config_sha256": None,
        "metrics_path": "metrics.json",
        "metrics_sha256": None,
        "error": None,
    }


def _bayes_grid(task: TaskData, grid_points: int) -> np.ndarray:
    return np.linspace(task.bounds[0], task.bounds[1], grid_points)


def _single_qubit_bayes_error(model, task: TaskData, grid_points: int) -> float:
    grid = _bayes_grid(task, grid_points)
    device = next(model.parameters()).device
    with torch.no_grad():
        probs = model.qubit_probabilities(
            torch.tensor(grid[:, None], dtype=torch.float64, device=device)
        )
    prob_one = probs[:, 0, 1].cpu().numpy()
    return bayes_error_binomial(prob_one, grid, task.class_intervals, model.num_shots)


def _run_qubit_classification(
    cfg: dict, task: TaskData, run_dir: Path
) -> dict[str, Any]:
    device = torch.device(cfg["device"])
    model_cfg, training_cfg = cfg["model"], cfg["training"]
    input_dim = task.x_train.shape[1]
    init_rng = np.random.default_rng(cfg["seed"])

    def build_model(restart_index: int):
        return build_sensor(model_cfg, input_dim, task.num_classes, init_rng).to(device)

    train_loader = build_dataloader(cfg, "train", task=task)
    eval_splits = {
        split: tensors_for_split(task, split, device)
        for split in ("train", "validation", "test")
    }
    logger.info(
        "TRAINING_STARTED | sensor=%s | register=%s | L=%d | S=%d | N=%d | restarts=%d | rounds=%d | epochs_per_round=%d | optimizer=adam | lr=%.3g | gradient=autograd+straight_through_multinomial",
        model_cfg["sensor"],
        _register_label(model_cfg),
        model_cfg["num_layers"],
        model_cfg["num_shots"],
        model_cfg["num_layers"] * model_cfg["num_shots"],
        training_cfg["num_models"],
        training_cfg["num_rounds"],
        training_cfg["epochs_per_round"],
        training_cfg["lr"],
    )
    start = time.perf_counter()
    candidates, states = train_candidates(
        build_model, train_loader, eval_splits, training_cfg
    )
    train_seconds = time.perf_counter() - start

    bayes_cfg = cfg.get("bayes", {})
    compute_bayes = (
        task.class_intervals is not None
        and model_cfg["sensor"] != "merlin"
        and model_cfg["num_qubits"] == 1
    )
    if compute_bayes:
        probe = build_model(0)
        logger.info(
            "EVALUATION_STARTED | metric=exact_bayes_error | candidates=%d",
            len(candidates),
        )
        for record, state in zip(candidates, states):
            probe.load_state_dict(state)
            record["bayes_error"] = _single_qubit_bayes_error(
                probe, task, int(bayes_cfg["grid_points"])
            )
        logger.info(
            "EVALUATION_COMPLETED | metric=exact_bayes_error | best=%.6f",
            min(r["bayes_error"] for r in candidates),
        )

    top_k = int(cfg["selection"]["top_k"])
    selections = {
        "selection_on_validation": select_top_k(
            candidates, "validation_accuracy", top_k
        ),
        "selection_on_test_authors": select_top_k(candidates, "test_accuracy", top_k),
    }
    for summary in selections.values():
        if compute_bayes:
            errors = np.array(
                [candidates[i]["bayes_error"] for i in summary["candidate_indices"]]
            )
            summary["bayes_error_percent_mean"] = float(100 * errors.mean())
            summary["bayes_error_percent_std"] = float(100 * errors.std())

    with (run_dir / "candidates.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(candidates[0].keys()))
        writer.writeheader()
        writer.writerows(candidates)
    logger.info("ARTIFACT_WRITTEN | path=candidates.csv")
    torch.save(
        [states[i] for i in selections["selection_on_validation"]["candidate_indices"]],
        run_dir / "selected_models.pt",
    )
    logger.info("ARTIFACT_WRITTEN | path=selected_models.pt")

    return {
        "experiment": "qubit_classification",
        "sensor": model_cfg["sensor"],
        "register": _register_label(model_cfg),
        "num_layers_L": model_cfg["num_layers"],
        "num_shots_S": model_cfg["num_shots"],
        "sensing_periods_N": model_cfg["num_layers"] * model_cfg["num_shots"],
        "gradient_method": "autograd through the state-vector simulation; straight-through estimator for the multinomial shot sampler",
        "trainable_parameters": sum(
            p.numel() for p in build_model(0).parameters() if p.requires_grad
        ),
        "candidates": candidates,
        **selections,
        "train_seconds": train_seconds,
    }


def _source_run_dir(source_cfg: dict, seed: int) -> Path:
    """The single completed run of ``source.candidate`` with this seed in ``source.sweep_dir``."""
    sweep_dir = _PAPER_DIR / source_cfg["sweep_dir"]
    matches = sorted(sweep_dir.glob(f"runs/{source_cfg['candidate']}_s{seed}/run_*"))
    if len(matches) != 1:
        raise ValueError(
            f"Expected exactly one source run for {source_cfg['candidate']} seed {seed} "
            f"in {sweep_dir}, found {len(matches)}"
        )
    status = json.loads((matches[0] / "run_status.json").read_text(encoding="utf-8"))
    if status["status"] != "COMPLETED":
        raise ValueError(
            f"Source run {matches[0]} is {status['status']}, not COMPLETED"
        )
    return matches[0]


def _paper_relative(path: Path) -> str:
    """``path`` relative to the paper folder when inside it, else absolute."""
    try:
        return str(path.relative_to(_PAPER_DIR))
    except ValueError:
        return str(path)


def _exact_probabilities(model, x: np.ndarray, batch_size: int = 4000) -> np.ndarray:
    with torch.no_grad():
        return np.concatenate(
            [
                model.joint_probabilities(
                    torch.tensor(x[start : start + batch_size], dtype=torch.float64)
                ).numpy()
                for start in range(0, x.shape[0], batch_size)
            ]
        )


def _run_count_bayes(cfg: dict, task: TaskData) -> dict[str, Any]:
    """Phase 5 control B-C34: Bayes-optimal read-out of saved sensors' shot counts.

    Re-evaluates the validation-selected models of a completed source run
    (``selected_models.pt``) with :mod:`lib.count_bayes` instead of their MLP.
    The source run must have the same ``task`` and ``model`` sections as ``cfg``.
    """
    source_dir = _source_run_dir(cfg["source"], cfg["seed"])
    snapshot = json.loads(
        (source_dir / "config_snapshot.json").read_text(encoding="utf-8")
    )
    for section in ("task", "model"):
        if snapshot[section] != cfg[section]:
            raise ValueError(
                f"The {section!r} section differs from the source run {source_dir}"
            )
    source_metrics = json.loads(
        (source_dir / "metrics.json").read_text(encoding="utf-8")
    )
    selected = source_metrics["selection_on_validation"]["candidate_indices"]
    states = torch.load(source_dir / "selected_models.pt", weights_only=True)
    if len(states) != len(selected):
        raise ValueError("selected_models.pt does not match the source selection")

    model_cfg = cfg["model"]
    model = build_sensor(
        model_cfg, task.x_train.shape[1], task.num_classes, np.random.default_rng(0)
    )
    patterns = count_patterns(
        2 ** int(model_cfg["num_qubits"]), int(model_cfg["num_shots"])
    )
    logger.info(
        "COUNT_BAYES_SETUP | source=%s | models=%d | outcomes=%d | shots=%d | patterns=%d",
        _paper_relative(source_dir),
        len(states),
        patterns.shape[1],
        int(model_cfg["num_shots"]),
        patterns.shape[0],
    )
    records = []
    for rank, (candidate_index, state) in enumerate(zip(selected, states)):
        model.load_state_dict(state)
        model.eval()
        train_probs = _exact_probabilities(model, task.x_train)
        decisions = bayes_decisions(
            patterns, train_probs, task.y_train, task.num_classes
        )
        record = {
            "rank": rank,
            "source_candidate_index": int(candidate_index),
            "mlp_test_error": 100
            * (1 - source_metrics["candidates"][candidate_index]["test_accuracy"]),
        }
        for split, x, y in (
            ("validation", task.x_val, task.y_val),
            ("test", task.x_test, task.y_test),
        ):
            logger.info(
                "EVALUATION_STARTED | split=%s | model=%d | metric=count_bayes_error",
                split,
                rank,
            )
            record[f"count_bayes_{split}_error"] = 100 * expected_error(
                patterns, decisions, _exact_probabilities(model, x), y
            )
            logger.info(
                "EVALUATION_COMPLETED | split=%s | model=%d | count_bayes_error_percent=%.6f",
                split,
                rank,
                record[f"count_bayes_{split}_error"],
            )
        records.append(record)

    def mean_std(key: str) -> tuple[float, float]:
        values = np.array([r[key] for r in records])
        return float(values.mean()), float(values.std())

    summary = {}
    for key in (
        "count_bayes_test_error",
        "count_bayes_validation_error",
        "mlp_test_error",
    ):
        summary[f"{key}_percent_mean"], summary[f"{key}_percent_std"] = mean_std(key)
    return {
        "experiment": "count_bayes_postprocessing",
        "sensor": model_cfg["sensor"],
        "register": _register_label(model_cfg),
        "num_layers_L": model_cfg["num_layers"],
        "num_shots_S": model_cfg["num_shots"],
        "sensing_periods_N": model_cfg["num_layers"] * model_cfg["num_shots"],
        "source_run": _paper_relative(source_dir),
        "source_models_sha256": sha256(source_dir / "selected_models.pt"),
        "num_count_patterns": int(patterns.shape[0]),
        "decision_rule": "plug-in Bayes on multinomial counts; class likelihood = mean over training inputs of the class; priors = training class frequencies",
        "models": records,
        "summary": summary,
    }


def _run_ramsey_bayes_curve(cfg: dict, task: TaskData) -> dict[str, Any]:
    grid = _bayes_grid(task, int(cfg["bayes"]["grid_points"]))
    prob_one = ramsey_prob_one(grid)
    curve = []
    for num_shots in cfg["bayes"]["sensing_periods"]:
        logger.info("EVALUATION_STARTED | metric=ramsey_bayes_error | N=%d", num_shots)
        error = bayes_error_binomial(
            prob_one, grid, task.class_intervals, int(num_shots)
        )
        curve.append(
            {"sensing_periods_N": int(num_shots), "bayes_error_percent": 100 * error}
        )
        logger.info(
            "EVALUATION_COMPLETED | metric=ramsey_bayes_error | N=%d | error_percent=%.4f",
            num_shots,
            100 * error,
        )
    return {
        "experiment": "ramsey_bayes_curve",
        "sensor": "qs_ramsey_analytic",
        "curve": curve,
    }


def train_and_evaluate(cfg: dict, run_dir: Path) -> dict[str, Any]:
    """Run one configured experiment and write its artifacts.

    Parameters
    ----------
    cfg : dict
        Resolved configuration from the shared runtime. Requires ``experiment.type``,
        ``task``, ``device`` and ``seed``; see ``configs/defaults.json``.
    run_dir : pathlib.Path
        Timestamped run directory created by the shared runtime.

    Returns
    -------
    dict
        The metrics written to ``metrics.json``.

    Raises
    ------
    ValueError
        If ``experiment.type`` is unknown.
    """
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    experiment_type = cfg["experiment"]["type"]
    if experiment_type not in _EXPERIMENT_TYPES:
        raise ValueError(
            f"Unknown experiment.type {experiment_type!r}; expected one of {_EXPERIMENT_TYPES}"
        )
    status_path = run_dir / "run_status.json"
    config_path = run_dir / "config_snapshot.json"
    if not config_path.exists():
        config_path.write_text(
            json.dumps(cfg, indent=2, default=_json_default), encoding="utf-8"
        )
    status = _initial_status(cfg, run_dir)
    status["config_sha256"] = sha256(config_path)
    write_json(status_path, status)
    logger.info(
        "RUN_STARTED | run_id=%s | seed=%s | experiment=%s | candidate=%s",
        status["run_id"],
        cfg["seed"],
        experiment_type,
        status["candidate"],
    )
    try:
        task, cache_path = load_task(cfg)
        splits = {
            "train": int(task.y_train.size),
            "validation": int(task.y_val.size),
            "test": int(task.y_test.size),
        }
        status["dataset"].update(
            {
                "splits": splits,
                "preprocessing": "none; phases in radians generated by the authors' seeded samplers (lib/tasks.py)",
                "subset": task.info,
                "cache_file": str(cache_path.name),
                "cache_sha256": sha256(cache_path),
            }
        )
        write_json(status_path, status)
        logger.info(
            "DATASET_READY | task=%s | splits=%s", task.name, json.dumps(splits)
        )

        if experiment_type == "qubit_classification":
            metrics = _run_qubit_classification(cfg, task, run_dir)
        elif experiment_type == "count_bayes_postprocessing":
            metrics = _run_count_bayes(cfg, task)
        else:
            metrics = _run_ramsey_bayes_curve(cfg, task)
        metrics.update({"task": task.name, "task_info": task.info, "seed": cfg["seed"]})

        metrics_path = run_dir / "metrics.json"
        write_json(metrics_path, metrics)
        logger.info("METRICS_WRITTEN | path=%s", metrics_path.name)
        status.update(
            status="COMPLETED",
            completed_at=utc_now(),
            metrics_sha256=sha256(metrics_path),
        )
        write_json(status_path, status)
        logger.info("RUN_COMPLETED | run_id=%s", status["run_id"])
        return metrics
    except Exception as exc:
        status.update(
            status="FAILED",
            completed_at=utc_now(),
            error={"type": type(exc).__name__, "message": str(exc)},
        )
        write_json(status_path, status)
        logger.exception("RUN_FAILED | run_id=%s", status["run_id"])
        raise
