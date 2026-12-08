"""Runtime entry point for the multi-photon QML scaling reproduction.

``train_and_evaluate(cfg, run_dir)`` dispatches on ``cfg["experiment"]``:

* ``capacity``: DQFIM ranks vs circuit size or training-set size (paper Fig. 2c,
  Fig. S1, Fig. 2d, Eqs. 6-7; experiments E1-E4).
* ``unitary_learning``: one training run of the 5x5 unitary-learning task (Fig. 3b,
  E6) with optional second round (Fig. S3, E7).
* ``metric_learning``: one training run on the vowel dataset (Fig. 4, E8, E9, E11)
  for photonic or classical models.
* ``recompute_hardware``: hardware figures and stored simulation curves recomputed
  from the authors' raw data (E5, E10).

Every run writes ``run.log``, ``run_status.json``, ``config_snapshot.json`` and
``metrics.json`` in ``run_dir`` (plus ``curves.npz`` with per-iteration arrays).
"""

from __future__ import annotations

import json
import logging
import math
import time
from pathlib import Path

import numpy as np
import torch

from runtime_lib.dtypes import dtype_label

from . import capacity, metric_learning, raw_data, unitary_learning
from .data import AuthorsMinibatches, paper_data_dir, vowel_splits
from .experiment_logging import (
    configure_logging,
    git_state,
    sha256,
    utc_now,
    write_json,
)

logger = logging.getLogger(__name__)

STATUS_SCHEMA_VERSION = 1
METRICS_FILE = "metrics.json"
CURVES_FILE = "curves.npz"


def _json_ready(value):
    if hasattr(value, "label") and hasattr(
        value, "torch"
    ):  # runtime DtypeSpec (a tuple)
        return value.label
    if isinstance(value, dict):
        return {str(k): _json_ready(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(v) for v in value]
    if isinstance(value, np.ndarray):
        return _json_ready(value.tolist())
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return None if not math.isfinite(float(value)) else float(value)
    return value


def _run_identity(cfg: dict, run_dir: Path) -> dict:
    return {
        "run_id": run_dir.name,
        "sweep_id": cfg.get("sweep", {}).get("sweep_id"),
        "candidate": cfg.get("sweep", {}).get("candidate"),
        "seed": cfg["seed"],
        "repetition": cfg.get("sweep", {}).get("repetition"),
    }


def _write_status(run_dir: Path, status: dict) -> None:
    write_json(run_dir / "run_status.json", _json_ready(status))


def train_and_evaluate(cfg: dict, run_dir: Path) -> None:
    """Run one configured experiment and write its artifacts to ``run_dir``.

    Parameters
    ----------
    cfg : dict
        Resolved configuration after defaults, overlays and CLI flags.
    run_dir : pathlib.Path
        Timestamped output directory created by the shared runtime.

    Raises
    ------
    KeyError
        If a required configuration key is missing.
    ValueError
        If the experiment name or dtype is not supported.
    """
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    level = getattr(logging, str(cfg["logging"]["level"]).upper())
    configure_logging(run_dir / "run.log", level=level)
    config_path = run_dir / "config_snapshot.json"
    if not config_path.exists():
        write_json(config_path, _json_ready(cfg))
    repo_root = next(
        p for p in Path(__file__).resolve().parents if (p / "runtime_lib").is_dir()
    )
    experiment = cfg["experiment"]
    status = {
        "schema_version": STATUS_SCHEMA_VERSION,
        **_run_identity(cfg, run_dir),
        "status": "RUNNING",
        "started_at": utc_now(),
        "completed_at": None,
        "code": git_state(repo_root),
        "experiment": experiment,
        "dataset": None,
        "selection": None,
        "log_path": "run.log",
        "config_path": "config_snapshot.json",
        "config_sha256": sha256(config_path),
        "metrics_path": None,
        "metrics_sha256": None,
        "error": None,
    }
    _write_status(run_dir, status)
    logger.info(
        "RUN_STARTED | run_id=%s | experiment=%s | seed=%s",
        run_dir.name,
        experiment,
        cfg["seed"],
    )
    try:
        if dtype_label(cfg["dtype"]) != "float64":
            raise ValueError(
                f"this reproduction simulates in complex128; set dtype float64, got {cfg['dtype']!r}"
            )
        handlers = {
            "capacity": _run_capacity,
            "unitary_learning": _run_unitary_learning,
            "metric_learning": _run_metric_learning,
            "recompute_hardware": _run_recompute_hardware,
        }
        if experiment not in handlers:
            raise ValueError(
                f"unknown experiment {experiment!r}; choose from {sorted(handlers)}"
            )
        started = time.perf_counter()
        metrics, curves, dataset, selection = handlers[experiment](cfg, run_dir)
        metrics["wall_clock_seconds"] = time.perf_counter() - started
        status["dataset"] = dataset
        status["selection"] = selection
        if curves:
            np.savez_compressed(run_dir / CURVES_FILE, **curves)
            logger.info("ARTIFACT_WRITTEN | path=%s", CURVES_FILE)
        write_json(run_dir / METRICS_FILE, _json_ready(metrics))
        logger.info("METRICS_WRITTEN | path=%s", METRICS_FILE)
        status.update(
            status="COMPLETED",
            completed_at=utc_now(),
            metrics_path=METRICS_FILE,
            metrics_sha256=sha256(run_dir / METRICS_FILE),
        )
        _write_status(run_dir, status)
        logger.info(
            "RUN_COMPLETED | run_id=%s | seconds=%.1f",
            run_dir.name,
            metrics["wall_clock_seconds"],
        )
    except Exception as exc:
        status.update(
            status="FAILED",
            completed_at=utc_now(),
            error={"type": type(exc).__name__, "message": str(exc)},
        )
        _write_status(run_dir, status)
        logger.exception("RUN_FAILED | run_id=%s", run_dir.name)
        raise


# --------------------------------------------------------------------------- capacity


def _run_capacity(cfg: dict, run_dir: Path):
    cfg_capacity = cfg["capacity"]
    mode = cfg_capacity["mode"]
    threshold = cfg_capacity["threshold"]
    dataset = {
        "name": "haar_random_fock_states",
        "splits": {},
        "preprocessing": "none",
        "subset": f"S_l Haar-random on |1..1 0..0>, mode={mode}",
    }
    # Evaluation only; the reported quantity is the DQFIM rank, maximized over circuit
    # size K to give R_L (Eq. 5).
    selection = {
        "name": "dqfim_rank",
        "direction": "maximize",
        "split": "synthetic",
        "checkpoint": "none (no training)",
    }
    logger.info("DATASET_READY | name=%s | mode=%s", dataset["name"], mode)
    rows = []
    if mode == "rank_vs_params":
        n_modes = cfg_capacity["n_modes"]
        for case in cfg_capacity["cases"]:
            n_photons, n_data = case["n_photons"], case["n_data"]
            maximal, spectrum = capacity.maximal_dqfim_rank(
                n_modes, n_photons, n_data, cfg["seed"], threshold
            )
            for n_mzis in cfg_capacity["mzi_counts"]:
                ranks = [
                    capacity.circuit_dqfim_rank(
                        n_modes, n_photons, n_mzis, n_data, cfg["seed"] + c, threshold
                    )[0]
                    for c in range(cfg_capacity["circuits_per_point"])
                ]
                rows.append(
                    {
                        "n_modes": n_modes,
                        "n_photons": n_photons,
                        "n_data": n_data,
                        "n_params": 2 * n_mzis,
                        "rank_mean": float(np.mean(ranks)),
                        "ranks": ranks,
                        "maximal_rank": maximal,
                        "eq6": capacity.eq6_maximal_rank(n_modes, n_photons, n_data),
                    }
                )
                logger.info(
                    "EVALUATION_COMPLETED | m=%d | n=%d | L=%d | K=%d | rank_mean=%.2f | maximal=%d | eq6=%d",
                    n_modes,
                    n_photons,
                    n_data,
                    2 * n_mzis,
                    np.mean(ranks),
                    maximal,
                    rows[-1]["eq6"],
                )
            logger.info(
                "SPECTRUM | m=%d | n=%d | L=%d | %s",
                n_modes,
                n_photons,
                n_data,
                json.dumps(spectrum),
            )
    elif mode == "rank_vs_data":
        for n_modes in cfg_capacity["n_modes_list"]:
            for n_photons in cfg_capacity["n_photons_list"]:
                if n_photons > n_modes:
                    continue
                for n_data in range(1, cfg_capacity["max_data"] + 1):
                    ranks, gaps = [], []
                    for repeat in range(cfg_capacity["maximal_seeds"]):
                        rank, spectrum = capacity.maximal_dqfim_rank(
                            n_modes, n_photons, n_data, cfg["seed"] + repeat, threshold
                        )
                        ranks.append(rank)
                        gaps.append(spectrum)
                    rows.append(
                        {
                            "n_modes": n_modes,
                            "n_photons": n_photons,
                            "n_data": n_data,
                            "maximal_ranks": ranks,
                            "eq6": capacity.eq6_maximal_rank(
                                n_modes, n_photons, n_data
                            ),
                            "smallest_kept_eigenvalue": min(
                                g["smallest_kept_eigenvalue"] for g in gaps
                            ),
                            "largest_dropped_eigenvalue": max(
                                (
                                    g["largest_dropped_eigenvalue"]
                                    for g in gaps
                                    if math.isfinite(g["largest_dropped_eigenvalue"])
                                ),
                                default=float("nan"),
                            ),
                        }
                    )
                    logger.info(
                        "EVALUATION_COMPLETED | m=%d | n=%d | L=%d | maximal_ranks=%s | eq6=%d",
                        n_modes,
                        n_photons,
                        n_data,
                        ranks,
                        rows[-1]["eq6"],
                    )
    else:
        raise ValueError(f"unknown capacity mode {mode!r}")
    metrics = {
        "experiment": "capacity",
        "mode": mode,
        "threshold": threshold,
        "rows": rows,
    }
    if mode == "rank_vs_data":
        metrics["critical_data_size"] = _critical_sizes(rows)
    else:
        metrics["all_plateaus_match_eq6"] = all(
            r["maximal_rank"] == r["eq6"] for r in rows
        )
    return metrics, {}, dataset, selection


def _critical_sizes(rows: list[dict]) -> list[dict]:
    """First L where every repeat reaches ``m^2 - 1``, against Eq. 7."""
    summary = []
    for n_modes, n_photons in sorted({(r["n_modes"], r["n_photons"]) for r in rows}):
        saturated = [
            r["n_data"]
            for r in rows
            if r["n_modes"] == n_modes
            and r["n_photons"] == n_photons
            and min(r["maximal_ranks"]) == n_modes**2 - 1
        ]
        summary.append(
            {
                "n_modes": n_modes,
                "n_photons": n_photons,
                "observed": min(saturated) if saturated else None,
                "eq7": capacity.eq7_critical_data_size(n_modes, n_photons),
                "rank_matches_eq6_everywhere": all(
                    set(r["maximal_ranks"]) == {r["eq6"]}
                    for r in rows
                    if r["n_modes"] == n_modes and r["n_photons"] == n_photons
                ),
            }
        )
    return summary


# ------------------------------------------------------------------ unitary learning


def _run_unitary_learning(cfg: dict, run_dir: Path):
    cfg_task = cfg["task"]
    problem = unitary_learning.build_problem(cfg_task)
    dataset = {
        "name": "haar_unitary_task",
        "splits": {"train": len(problem.inputs)},
        "preprocessing": "none",
        "subset": f"m={cfg_task['n_modes']}, n={cfg_task['n_photons']}, L={cfg_task['n_states']}, "
        f"inputs={cfg_task['training_inputs']}, target_seed={cfg_task['target_seed']}",
    }
    selection = {
        "name": "train_loss",
        "direction": "minimize",
        "split": "train",
        "checkpoint": "best_and_final",
    }
    logger.info(
        "DATASET_READY | name=haar_unitary_task | inputs=%s",
        [list(s) for s in problem.inputs],
    )
    result = unitary_learning.train(problem, cfg["training"], cfg_task["init_seed"])
    final = unitary_learning.evaluate(problem, result["final_params"])
    best = {k: v for k, v in result["best"].items() if k != "params"}
    logger.info(
        "EVALUATION_COMPLETED | split=train | final_closeness_eq8=%.6f | best_closeness_eq8=%.6f",
        final["closeness_eq8"],
        best["closeness_eq8"],
    )
    metrics = {
        "experiment": "unitary_learning",
        "n_modes": cfg_task["n_modes"],
        "n_photons": cfg_task["n_photons"],
        "n_states": cfg_task["n_states"],
        "training_inputs": [list(s) for s in problem.inputs],
        "optimizer": cfg["training"]["optimizer"],
        "loss": cfg_task["loss"],
        "final": final,
        "best": best,
        "success_threshold": cfg_task["success_threshold"],
        "success_final": final["closeness_eq8"] < cfg_task["success_threshold"],
    }
    if cfg_task["second_round"]["enabled"]:
        metrics["second_round"] = unitary_learning.second_round(
            problem,
            result["best"]["params"],
            cfg_task["second_round"],
            cfg_task["init_seed"],
        )
        logger.info(
            "EVALUATION_COMPLETED | split=second_round | %s", metrics["second_round"]
        )
    curves = dict(result["history"])
    curves["final_params"] = result["final_params"].numpy()
    curves["target_unitary"] = problem.target.numpy()
    return metrics, curves, dataset, selection


# ------------------------------------------------------------------- metric learning


def _resolve_model_config(cfg_model: dict) -> dict:
    """Expand named input states and matched embedding dimensions."""
    resolved = dict(cfg_model)
    if resolved["kind"] in ("quantum", "merlin"):
        n_photons = resolved["n_photons"]
        named = {
            "leading_ones": [1] * n_photons
            + [0] * (metric_learning.N_MODES - n_photons),
            "hardware_n2": [1, 0, 0, 0, 0, 1],
            "hardware_n1": {
                "real": [math.sqrt(0.5), 0, 0, 0, 0, 0],
                "imag": [0, 0, 0, 0, 0, math.sqrt(0.5)],
            },
        }
        if isinstance(resolved["input_state"], str):
            resolved["input_state"] = named[resolved["input_state"]]
    elif (
        resolved["kind"] == "classical"
        and resolved["embedding_dimension"] == "match_quantum"
    ):
        resolved["embedding_dimension"] = math.comb(
            metric_learning.N_MODES, resolved["n_photons"]
        )
    return resolved


def _run_metric_learning(cfg: dict, run_dir: Path):
    splits, dataset = vowel_splits(cfg)
    logger.info(
        "DATASET_READY | name=vowel_formants | train=%d | test=%d | scaling=%s | split=%s",
        len(splits["train_full"][1]),
        len(splits["test"][1]),
        cfg["dataset"]["scaling"],
        cfg["dataset"]["split"],
    )
    cfg_model = _resolve_model_config(cfg["model"])
    # Seed immediately before model creation, as the authors' scripts do, so the
    # parameter initialization and minibatch stream follow theirs for the same seed.
    torch.manual_seed(cfg["seed"])
    model = metric_learning.build_model(cfg_model).to(torch.device(cfg["device"]))
    batches = AuthorsMinibatches(*splits["train_full"])
    threshold = cfg["training"]["threshold"]
    result = metric_learning.train(model, batches, splits, cfg["training"], threshold)
    final = result["final"]
    metrics = {
        "experiment": "metric_learning",
        "model": _json_ready(cfg_model),
        "trainable_parameters": metric_learning.count_trainable_parameters(model),
        "embedding_dimension": model.embedding_dimension,
        "threshold": threshold,
        "final": final,
        "best_test_loss": float(np.min(result["history"]["test_loss"])),
    }
    # With the tuning split the "test" fields hold the 35 validation samples.
    evaluated_split = (
        "validation (authors_validation)"
        if cfg["dataset"]["split"] == "authors_validation"
        else "test"
    )
    metrics["evaluated_split"] = evaluated_split
    selection = {
        "name": "none (final epoch reported)",
        "direction": "minimize",
        "split": evaluated_split,
        "checkpoint": "final",
    }
    return metrics, result["history"], dataset, selection


# --------------------------------------------------------------- recompute hardware


def _run_recompute_hardware(cfg: dict, run_dir: Path):
    cfg_recompute = cfg["recompute"]
    raw_dir = paper_data_dir(cfg) / raw_data.RAW_DIRNAME
    splits, vowel_dataset = vowel_splits(cfg)
    test_labels = splits["test"][1].cpu()
    dataset = {
        "name": "authors_raw_data",
        "splits": {"test": int(test_labels.numel())},
        "preprocessing": "none (measured data)",
        "subset": "light156/MultiphoQML@555e9e5 experimental_raw_data + fig4/sim_all_logs.npy",
        "vowel_sha256": vowel_dataset["sha256"],
    }
    # Evaluation only; the recomputed quantities are closeness (unitary) and test loss
    # (metric), both minimized, read at every recorded hardware step.
    selection = {
        "name": "closeness_and_test_loss",
        "direction": "minimize",
        "split": "test",
        "checkpoint": "all recorded steps",
    }
    logger.info("DATASET_READY | name=authors_raw_data | path=%s", raw_dir)
    metrics: dict = {
        "experiment": "recompute_hardware",
        "unitary": {},
        "unitary_second_round": {},
        "metric": {},
    }
    curves: dict[str, np.ndarray] = {}
    for run_name in cfg_recompute["unitary_runs"]:
        result = raw_data.unitary_hardware_curves(raw_dir, run_name)
        metrics["unitary"][run_name] = {
            "epochs": int(result["epoch"][-1]),
            "final_closeness_identity_permutation": result[
                "closeness_identity_permutation"
            ][-1],
            "final_closeness_eq8": result["closeness_eq8"][-1],
            "min_closeness_identity_permutation": result[
                "closeness_identity_permutation"
            ].min(),
            "argmin_epoch": int(
                result["epoch"][result["closeness_identity_permutation"].argmin()]
            ),
            "min_closeness_eq8": result["closeness_eq8"].min(),
        }
        for key in ("epoch", "closeness_identity_permutation", "closeness_eq8"):
            curves[f"unitary_{run_name}_{key}"] = result[key]
        logger.info(
            "EVALUATION_COMPLETED | split=unitary_%s | %s",
            run_name,
            metrics["unitary"][run_name],
        )
    for run_name, first_round_epoch in cfg_recompute["unitary_second_round"].items():
        result = raw_data.unitary_second_round_curve(
            raw_dir, run_name, first_round_epoch
        )
        metrics["unitary_second_round"][run_name] = {
            "first_round_epoch": first_round_epoch,
            "final_closeness_full": result["closeness_full"][-1],
            "min_closeness_full": result["closeness_full"].min(),
        }
        curves[f"second_round_{run_name}_closeness_full"] = result["closeness_full"]
        logger.info(
            "EVALUATION_COMPLETED | split=second_round_%s | %s",
            run_name,
            metrics["unitary_second_round"][run_name],
        )
    for run in cfg_recompute["metric_runs"]:
        result = raw_data.metric_hardware_curves(
            raw_dir,
            run["name"],
            test_labels,
            run["threshold"],
            cfg_recompute["gram_steps"],
        )
        accuracy_at = dict(
            zip(result["test_step"].tolist(), result["test_pair_accuracy"].tolist())
        )
        metrics["metric"][run["name"]] = {
            "threshold": run["threshold"],
            "train_steps": int(result["train_step"][-1]),
            "last_test_step": int(result["test_step"][-1]),
            "test_pair_accuracy_at": {
                str(s): accuracy_at[s] for s in cfg_recompute["gram_steps"]
            },
            "final_test_loss": result["test_loss"][-1],
            "final_test_pair_accuracy": result["test_pair_accuracy"][-1],
        }
        for key, value in result.items():
            curves[f"metric_{run['name']}_{key}"] = value
        logger.info(
            "EVALUATION_COMPLETED | split=metric_%s | %s",
            run["name"],
            metrics["metric"][run["name"]],
        )
    summary = raw_data.simulation_log_summary(
        raw_dir, cfg_recompute["simulation_horizon"]
    )
    metrics["simulation_logs"] = {
        key: {
            "n_seeds": int(value["n_seeds"]),
            "final_test_loss_mean": float(value["test_loss_mean"][-1]),
            "final_test_loss_std": float(value["test_loss_std"][-1]),
            "final_test_acc_mean": float(value["test_acc_mean"][-1]),
            "epochs_run_min": int(value["epochs_run"].min()),
            "epochs_run_max": int(value["epochs_run"].max()),
        }
        for key, value in summary.items()
    }
    for key, value in summary.items():
        for field in (
            "test_loss_mean",
            "test_loss_std",
            "test_acc_mean",
            "final_test_loss",
        ):
            curves[f"simlog_{key}_{field}"] = value[field]
    logger.info("EVALUATION_COMPLETED | split=simulation_logs | keys=%d", len(summary))
    return metrics, curves, dataset, selection
