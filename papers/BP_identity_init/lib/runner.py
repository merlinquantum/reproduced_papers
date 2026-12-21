"""Runtime entry point for the identity-block initialization reproduction.

``train_and_evaluate`` dispatches on ``cfg["experiment"]["name"]``:

- ``gradient_variance``: Figs. 1 and 3 (:mod:`lib.gradient_variance`).
- ``training``: Figs. 2 and 4 (:mod:`lib.training`).
- ``classical_baseline``: logistic-regression context for Fig. 2
  (:mod:`lib.classical`).
- ``haar_check``: appendix Eq. 33 (:mod:`lib.haar`).
- ``merlin_gradient_variance``: MerLin photonic adaptation of Fig. 1
  (:mod:`lib.photonic_merlin`); an adaptation, not part of the reproduction.
- ``merlin_training``: MerLin photonic adaptation of Fig. 2
  (:mod:`lib.photonic_merlin_training`); also an adaptation.
- ``merlin_vqe``: energy minimization on the photonic mesh, a Phase 5
  extension that is not in the paper (:mod:`lib.photonic_merlin_vqe`).
- ``dual_rail_check``: the paper's circuit compiled to dual-rail photonic
  qubits with heralded CZ gates and checked against the qubit simulator
  (:mod:`lib.dual_rail`).

Artifacts written to ``run_dir`` (paths in ``run_status.json`` are relative):

``run.log``
    Lifecycle, per-iteration and per-evaluation records.
``run_status.json``
    Structured run state (``RUNNING`` then ``COMPLETED`` or ``FAILED``).
``config_snapshot.json``
    Resolved configuration (written by the shared runtime).
``metrics.json``
    Structured results of the experiment.
``*.npz``
    Per-parameter variance maps or training curves, named in ``metrics.json``.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any

import torch

from runtime_lib.dtypes import dtype_label, dtype_torch

from .classical import run_classical_baseline
from .dual_rail import run_dual_rail_check
from .experiment_logging import git_state, sha256, utc_now, write_json
from .gradient_variance import run_gradient_variance
from .haar import run_haar_check
from .photonic_merlin import INPUT_MNIST_AMPLITUDE, run_merlin_gradient_variance
from .photonic_merlin_training import run_merlin_training
from .photonic_merlin_vqe import run_merlin_vqe
from .training import OBJECTIVE_BINARY_CROSS_ENTROPY, run_training

logger = logging.getLogger(__name__)

_REPO_ROOT = Path(__file__).resolve().parents[3]
STATUS_SCHEMA_VERSION = 1

EXPERIMENT_RUNNERS = {
    "gradient_variance": run_gradient_variance,
    "training": run_training,
    "classical_baseline": run_classical_baseline,
    "haar_check": run_haar_check,
    "merlin_gradient_variance": run_merlin_gradient_variance,
    "merlin_training": run_merlin_training,
    "merlin_vqe": run_merlin_vqe,
    "dual_rail_check": run_dual_rail_check,
}


def _uses_mnist(cfg: dict[str, Any]) -> bool:
    experiment_name = cfg["experiment"]["name"]
    if experiment_name == "classical_baseline":
        return True
    if experiment_name == "training":
        return cfg["training"]["objective"] == OBJECTIVE_BINARY_CROSS_ENTROPY
    if experiment_name == "gradient_variance":
        return cfg["input_state"]["kind"] == "mnist_amplitude"
    if experiment_name in ("merlin_gradient_variance", "merlin_training"):
        return cfg["photonic"]["input"] == INPUT_MNIST_AMPLITUDE
    return False


def _dataset_record(cfg: dict[str, Any]) -> dict[str, Any]:
    if not _uses_mnist(cfg):
        return {"name": "none", "splits": [], "preprocessing": "none", "subset": "none"}
    data_cfg = cfg["data"]
    return {
        "name": data_cfg["dataset"],
        "splits": ["train"],
        "preprocessing": (
            "bilinear resize to 2^ceil(n/2) x 2^floor(n/2) pixels, row-major "
            "flatten, unit L2 norm; label 1 for even digits"
        ),
        "subset": (
            f"{data_cfg['num_images']} images, random permutation with "
            f"subset_seed={data_cfg['subset_seed']}"
        ),
    }


def _selection_record(cfg: dict[str, Any]) -> dict[str, Any]:
    # No model selection or checkpoint choice happens in this reproduction:
    # every arm is reported at the fixed final iteration. The record names the
    # headline metric of the experiment and its direction.
    experiment_name = cfg["experiment"]["name"]
    if experiment_name == "merlin_vqe" or (
        experiment_name == "training" and not _uses_mnist(cfg)
    ):
        return {
            "name": "final_energy_mean",
            "direction": "minimize",
            "split": "none",
            "checkpoint": "final iteration (no selection performed)",
        }
    if experiment_name in ("training", "classical_baseline", "merlin_training"):
        return {
            "name": "final_accuracy_mean",
            "direction": "maximize",
            "split": "train",
            "checkpoint": "final iteration (no selection performed)",
        }
    return {
        "name": "gradient_variance",
        "direction": "maximize",
        "split": "none",
        "checkpoint": "none (no selection performed)",
    }


def _select_arms(cfg: dict[str, Any]) -> dict[str, Any]:
    """Keep only the arms named by ``arm_filter`` (``--arms a,b``).

    One run then covers a subset of the arms, so the arms of an experiment can
    be spread over parallel jobs. Arms are independent of each other: an arm
    run alone gives the same numbers as the same arm run with the others.
    ``arm_filter = None`` keeps every arm.
    """
    arm_filter = cfg["arm_filter"]
    if arm_filter is None:
        return cfg
    requested_names = [name.strip() for name in arm_filter.split(",")]
    available_names = [arm["name"] for arm in cfg["arms"]]
    unknown_names = sorted(set(requested_names) - set(available_names))
    if unknown_names:
        raise ValueError(
            f"Unknown arm(s) {unknown_names} in arm_filter; the config defines "
            f"{available_names}."
        )
    selected_arms = [arm for arm in cfg["arms"] if arm["name"] in requested_names]
    return {**cfg, "arms": selected_arms}


def _ensure_config_snapshot(cfg: dict[str, Any], run_dir: Path) -> Path:
    """Return the config snapshot, writing it when the runtime did not."""
    snapshot_path = run_dir / "config_snapshot.json"
    if not snapshot_path.exists():
        # Direct calls (tests, notebooks) bypass the shared runtime. The dtype
        # entry is a resolved object there, so store its label.
        serializable = {**cfg, "dtype": dtype_label(cfg["dtype"])}
        snapshot_path.write_text(json.dumps(serializable, indent=2), encoding="utf-8")
    return snapshot_path


def _ensure_utf8_run_log(run_dir: Path) -> logging.Handler | None:
    """Make sure ``run.log`` receives records encoded as UTF-8.

    The shared runtime opens ``run.log`` with the locale encoding. On a
    non-UTF-8 locale a traceback that contains a non-ASCII path would then make
    the log unreadable as UTF-8, so that handler is swapped for a UTF-8 one on
    the same file. When no handler exists (direct calls from tests or
    notebooks), one is created and returned so the caller can detach it.
    """
    log_path = (run_dir / "run.log").resolve()
    root_logger = logging.getLogger()
    for handler in list(root_logger.handlers):
        if (
            isinstance(handler, logging.FileHandler)
            and Path(handler.baseFilename).resolve() == log_path
        ):
            encoding = (handler.encoding or "").lower().replace("-", "")
            if encoding != "utf8":
                replacement = logging.FileHandler(log_path, encoding="utf-8")
                replacement.setFormatter(handler.formatter)
                replacement.setLevel(handler.level)
                root_logger.removeHandler(handler)
                handler.close()
                root_logger.addHandler(replacement)
            return None
    handler = logging.FileHandler(log_path, encoding="utf-8")
    handler.setFormatter(
        logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    )
    root_logger.addHandler(handler)
    if root_logger.level > logging.INFO or root_logger.level == logging.NOTSET:
        root_logger.setLevel(logging.INFO)
    return handler


def train_and_evaluate(cfg: dict[str, Any], run_dir: Path) -> None:
    """Run the configured experiment and write its evidence files.

    Parameters
    ----------
    cfg : dict
        Resolved experiment configuration.
    run_dir : pathlib.Path
        Timestamped output directory created by the shared runtime.

    Raises
    ------
    Exception
        Any failure is recorded in ``run_status.json`` and ``run.log`` and then
        re-raised.
    """
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    added_handler = _ensure_utf8_run_log(run_dir)
    config_path = _ensure_config_snapshot(cfg, run_dir)
    experiment_name = cfg["experiment"]["name"]

    status: dict[str, Any] = {
        "schema_version": STATUS_SCHEMA_VERSION,
        "run_id": run_dir.name,
        "sweep_id": None,
        "candidate": {"experiment": experiment_name},
        "seed": cfg["seed"],
        "repetition": None,
        "status": "RUNNING",
        "started_at": utc_now(),
        "completed_at": None,
        "code": git_state(_REPO_ROOT),
        "dataset": _dataset_record(cfg),
        "selection": _selection_record(cfg),
        "log_path": "run.log",
        "config_path": config_path.name,
        "config_sha256": sha256(config_path),
        "metrics_path": None,
        "metrics_sha256": None,
        "error": None,
    }
    write_json(run_dir / "run_status.json", status)
    logger.info(
        "RUN_STARTED | run_id=%s | experiment=%s | seed=%s | device=%s | dtype=%s",
        status["run_id"],
        experiment_name,
        cfg["seed"],
        cfg["device"],
        dtype_label(cfg["dtype"]),
    )

    try:
        if experiment_name not in EXPERIMENT_RUNNERS:
            raise ValueError(
                f"Unknown experiment '{experiment_name}'. Expected one of "
                f"{sorted(EXPERIMENT_RUNNERS)}."
            )
        real_dtype = dtype_torch(cfg["dtype"])
        if real_dtype is None:
            raise ValueError("The configuration must set dtype (float32 or float64).")
        device = torch.device(cfg["device"])
        cfg = _select_arms(cfg)

        started = time.perf_counter()
        metrics = EXPERIMENT_RUNNERS[experiment_name](cfg, run_dir, real_dtype, device)
        metrics["wall_clock_seconds"] = time.perf_counter() - started

        metrics_path = run_dir / "metrics.json"
        write_json(metrics_path, metrics)
        logger.info(
            "METRICS_WRITTEN | path=%s | wall_clock_seconds=%.1f",
            metrics_path.name,
            metrics["wall_clock_seconds"],
        )
        status.update(
            status="COMPLETED",
            completed_at=utc_now(),
            metrics_path=metrics_path.name,
            metrics_sha256=sha256(metrics_path),
        )
        write_json(run_dir / "run_status.json", status)
        logger.info("RUN_COMPLETED | run_id=%s", status["run_id"])
    except Exception as error:
        status.update(
            status="FAILED",
            completed_at=utc_now(),
            error={"type": type(error).__name__, "message": str(error)},
        )
        write_json(run_dir / "run_status.json", status)
        logger.exception("RUN_FAILED | run_id=%s", status["run_id"])
        raise
    finally:
        if added_handler is not None:
            logging.getLogger().removeHandler(added_handler)
            added_handler.close()
