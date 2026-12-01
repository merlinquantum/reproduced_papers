"""Runtime entry point for the adversarial_robustness_guarantees reproduction.

One run executes one experiment from :data:`EXPERIMENTS` (E1-E10 in
:mod:`lib.experiments`, E11-E13 MerLin adaptation in :mod:`lib.photonic_experiments`,
E14 Phase 05 fair comparison in :mod:`lib.fair_comparison`),
selected by ``cfg["experiment"]["name"]``. Artifacts written to ``run_dir``
(the reproduction's public contract):

``run.log``
    Human-readable lifecycle, progress and evaluation log.
``run_status.json``
    Structured status under the experiment-logging contract.
``config_snapshot.json``
    Resolved configuration (written by the shared runtime).
``metrics.json``
    Structured metrics of the experiment.
``*.npz``
    Raw per-circuit arrays for experiments that produce curves.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import torch

from .experiment_logging import (
    configure_logging,
    git_state,
    sha256,
    utc_now,
    write_json,
)
from .experiments import (
    DEVICE_EXPERIMENTS as QUBIT_DEVICE_EXPERIMENTS,
)
from .experiments import (
    EXPERIMENTS as QUBIT_EXPERIMENTS,
)
from .experiments import (
    REDUCED_PRECISION_EXPERIMENTS,
    _precision_label,
)
from .fair_comparison import (
    FAIR_COMPARISON_DEVICE_EXPERIMENTS,
    FAIR_COMPARISON_EXPERIMENTS,
)
from .photonic_experiments import PHOTONIC_DEVICE_EXPERIMENTS, PHOTONIC_EXPERIMENTS

# E1-E10 reproduce the paper; E11-E13 are the Phase 04 MerLin adaptation;
# E14 is the Phase 05 fair comparison (matched input-space attacks).
EXPERIMENTS = {
    **QUBIT_EXPERIMENTS,
    **PHOTONIC_EXPERIMENTS,
    **FAIR_COMPARISON_EXPERIMENTS,
}
DEVICE_EXPERIMENTS = (
    QUBIT_DEVICE_EXPERIMENTS
    | PHOTONIC_DEVICE_EXPERIMENTS
    | FAIR_COMPARISON_DEVICE_EXPERIMENTS
)

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 1
_LOG_LEVELS = {
    "debug": logging.DEBUG,
    "info": logging.INFO,
    "warning": logging.WARNING,
    "error": logging.ERROR,
}


def _dataset_descriptor(cfg: dict) -> dict[str, Any]:
    data = cfg["data"]
    if data["kind"] == "mnist_pca":
        return {
            "name": f"MNIST digits {data['digits'][0]} vs {data['digits'][1]}",
            "splits": {
                "train": "MNIST train minus validation",
                "validation": data["validation_fraction"],
                "test": "MNIST test",
            },
            "preprocessing": f"pixels/255, PCA to {cfg['n_qubits']} components (train fit), {data['feature_scaling']} to [0, {data['angle_max']}], placement {data['feature_placement']}",
            "subset": "full two-digit subset",
        }
    if data["kind"] == "haar_product":
        return {
            "name": "Haar-random product states",
            "splits": {"train": data.get("train_size"), "test": data.get("test_size")},
            "preprocessing": "none (generated)",
            "subset": "full",
        }
    if data["kind"] == "generated":
        return {
            "name": data["description"],
            "splits": {},
            "preprocessing": "none (generated)",
            "subset": "full",
        }
    raise ValueError(f"Unknown data kind '{data['kind']}'")


def _json_default(value: Any) -> str:
    return str(value)


def train_and_evaluate(cfg: dict, run_dir: Path) -> None:
    """Run the configured experiment and write its evidence to ``run_dir``.

    Parameters
    ----------
    cfg : dict
        Resolved configuration (defaults, config overlay and CLI flags applied).
        Required keys: ``experiment.name``, ``data.kind``, ``selection``,
        ``seed``, ``device``.
    run_dir : pathlib.Path
        Timestamped run directory created by the shared runtime.

    Raises
    ------
    ValueError
        If the experiment name is unknown, the device is not ``cpu`` or ``cuda``,
        or CUDA is requested for a CPU-only experiment.
    """
    run_dir = Path(run_dir)
    level = _LOG_LEVELS[cfg["logging"]["level"]]
    configure_logging(run_dir / "run.log", level=level)
    experiment_name = cfg["experiment"]["name"]
    if experiment_name not in EXPERIMENTS:
        raise ValueError(
            f"Unknown experiment '{experiment_name}'; expected one of {sorted(EXPERIMENTS)}"
        )
    device = torch.device(cfg["device"])
    if device.type not in {"cpu", "cuda"}:
        # MPS has no complex128; the simulation is complex128 by default.
        raise ValueError(f"device must be 'cpu' or 'cuda[:k]', got '{cfg['device']}'")
    if device.type == "cuda":
        if experiment_name not in DEVICE_EXPERIMENTS:
            raise ValueError(
                f"'{experiment_name}' runs on the CPU only; CUDA is supported by "
                f"{sorted(DEVICE_EXPERIMENTS)}"
            )
        if not torch.cuda.is_available():
            raise ValueError(
                f"device '{cfg['device']}' requested but CUDA is unavailable"
            )
    precision = _precision_label(cfg)
    if precision != "float64" and experiment_name not in REDUCED_PRECISION_EXPERIMENTS:
        raise ValueError(
            f"dtype '{precision}' is only supported by {sorted(REDUCED_PRECISION_EXPERIMENTS)}; "
            f"'{experiment_name}' runs in float64/complex128"
        )

    config_path = run_dir / "config_snapshot.json"
    if not config_path.exists():
        config_path.write_text(
            json.dumps(cfg, indent=2, default=_json_default), encoding="utf-8"
        )
    run_id = run_dir.name
    status: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "run_id": run_id,
        "sweep_id": cfg.get("sweep_id"),
        "candidate": cfg.get("candidate", {"experiment": experiment_name}),
        "seed": cfg["seed"],
        "repetition": cfg.get("repetition", 0),
        "status": "RUNNING",
        "started_at": utc_now(),
        "completed_at": None,
        "code": git_state(Path(__file__).resolve().parents[3]),
        "dataset": _dataset_descriptor(cfg),
        "selection": cfg["selection"],
        "log_path": "run.log",
        "config_path": "config_snapshot.json",
        "config_sha256": sha256(config_path),
        "metrics_path": "metrics.json",
        "metrics_sha256": None,
        "error": None,
    }
    write_json(run_dir / "run_status.json", status)
    logger.info(
        "RUN_STARTED | run_id=%s | experiment=%s | seed=%s",
        run_id,
        experiment_name,
        cfg["seed"],
    )
    try:
        metrics, artifacts = EXPERIMENTS[experiment_name](cfg, run_dir)
        metrics["artifacts"] = artifacts
        metrics_path = run_dir / "metrics.json"
        write_json(metrics_path, metrics)
        logger.info("METRICS_WRITTEN | path=metrics.json | artifacts=%s", artifacts)
        status.update(
            status="COMPLETED",
            completed_at=utc_now(),
            metrics_sha256=sha256(metrics_path),
        )
        write_json(run_dir / "run_status.json", status)
        logger.info("RUN_COMPLETED | run_id=%s", run_id)
    except Exception as exc:
        status.update(
            status="FAILED",
            completed_at=utc_now(),
            error={"type": type(exc).__name__, "message": str(exc)},
        )
        write_json(run_dir / "run_status.json", status)
        logger.exception("RUN_FAILED | run_id=%s", run_id)
        raise
