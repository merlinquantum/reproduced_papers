"""Runtime entry point for the QIML spatiotemporal-chaos reproduction (E1, KS).

Pipeline for one run (one prior arm, one seed):

1. load the KS subset and split it by trajectory (``lib/data.py``);
2. fix value bins on the training split and fit the configured prior
   (``lib/priors.py``: none, QCBM Q-Prior, empirical, GMM or uniform);
3. train the Koopman predictor with the prior terms (``lib/training.py``);
4. evaluate autoregressive rollouts on validation and test trajectories
   (``lib/metrics.py``).

Artifacts written to ``run_dir`` (public reproduction contract):

* ``run.log`` (shared runtime) and ``config_snapshot.json`` (shared runtime);
* ``run_status.json`` — RUNNING → COMPLETED | FAILED (experiment-logging contract);
* ``metrics.json`` — prior diagnostics, training history, rollout metrics;
* ``prior.npy`` — prior probabilities over value bins (prior arms only);
* ``value_bins.npy`` — bin edges shared by all arms of the run;
* ``rollout_curves_{val,test}.npz`` — pooled PDFs, spectra, autocorrelations
  and one example rollout;
* ``model_state.pt`` — best-validation predictor weights (when
  ``output.save_checkpoint`` is true).
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .data import build_dataloader, load_ks_splits
from .experiment_logging import git_state, sha256, utc_now, write_json
from .metrics import evaluate_rollouts
from .models import KoopmanAE1D, count_trainable_parameters
from .priors import build_prior, make_value_binning, prior_fit_quality
from .training import train_predictor

logger = logging.getLogger(__name__)

_REPO_ROOT = Path(__file__).resolve().parents[3]
_SCHEMA_VERSION = 1


def _json_default(value: Any) -> Any:
    if hasattr(value, "label"):  # runtime_lib DtypeSpec
        return value.label
    return str(value)


def _initial_status(cfg: dict[str, Any], run_dir: Path) -> dict[str, Any]:
    run_cfg = cfg.get("run", {})
    return {
        "schema_version": _SCHEMA_VERSION,
        "run_id": run_dir.name,
        "sweep_id": run_cfg.get("sweep_id"),
        "candidate": run_cfg.get("candidate", cfg["prior"]["kind"]),
        "seed": cfg["seed"],
        "repetition": run_cfg.get("repetition", 0),
        "status": "RUNNING",
        "started_at": utc_now(),
        "completed_at": None,
        "code": git_state(_REPO_ROOT),
        "dataset": {
            "name": cfg["dataset"]["name"],
            "splits": None,
            "preprocessing": None,
            "subset": None,
        },
        "selection": {
            "name": "val_one_step_mse",
            "direction": "minimize",
            "split": "validation",
            "checkpoint": "best validation one-step MSE over epochs (released selection rule)",
        },
        "log_path": "run.log",
        "config_path": "config_snapshot.json",
        "config_sha256": None,
        "metrics_path": "metrics.json",
        "metrics_sha256": None,
        "error": None,
    }


def _validate_config(cfg: dict[str, Any]) -> None:
    prior = cfg["prior"]
    if prior["kind"] == "qcbm" and int(prior["n_bins"]) != 2 ** int(prior["n_qubits"]):
        raise ValueError(
            f"prior.n_bins={prior['n_bins']} must equal 2**prior.n_qubits={2 ** int(prior['n_qubits'])}"
        )
    if int(prior["n_bins"]) % int(cfg["loss"]["target_bins"]) != 0:
        raise ValueError("prior.n_bins must be a multiple of loss.target_bins")


def train_and_evaluate(cfg: dict[str, Any], run_dir: Path) -> dict[str, Any]:
    """Run one configured E1 experiment end to end.

    Parameters
    ----------
    cfg : dict
        Resolved configuration (``dataset``, ``prior``, ``model``, ``loss``,
        ``training``, ``evaluation``, ``output``, ``seed``, ``device``).
    run_dir : pathlib.Path
        Output directory created by the shared runtime.

    Returns
    -------
    dict
        The metrics written to ``metrics.json``.
    """
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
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
        "RUN_STARTED | run_id=%s | seed=%s | prior=%s | variant=%s | device=%s",
        status["run_id"],
        cfg["seed"],
        cfg["prior"]["kind"],
        cfg["loss"]["prior_variant"],
        cfg["device"],
    )
    try:
        _validate_config(cfg)
        seed = int(cfg["seed"])
        torch.manual_seed(seed)
        device = torch.device(cfg["device"])

        splits = load_ks_splits(cfg)
        status["dataset"].update(
            splits=splits.info["splits"],
            preprocessing=splits.info["preprocessing"],
            subset=splits.info["subset"],
            file_fingerprint_sha256=splits.info["file_fingerprint_sha256"],
        )
        write_json(status_path, status)
        logger.info(
            "DATASET_READY | %s | splits=%s",
            splits.info["subset"],
            json.dumps(splits.info["splits"]),
        )

        train_values = splits.trajectories["train"][
            :, : int(cfg["dataset"]["train_window"]) + 1
        ]
        binning = make_value_binning(train_values, int(cfg["prior"]["n_bins"]))
        np.save(run_dir / "value_bins.npy", binning.edges)
        prior = build_prior(cfg["prior"], train_values, binning, seed)
        train_hist = binning.histogram(train_values)
        test_hist = binning.histogram(splits.trajectories["test"])
        prior_diagnostics = {
            "kind": prior.kind,
            "trainable_params": prior.trainable_params,
            "stored_numbers": prior.stored_numbers,
            "n_bins": binning.n_bins,
            "value_range": [float(binning.edges[0]), float(binning.edges[-1])],
            "fit": prior.fit,
            "vs_train_histogram": prior_fit_quality(prior.probs, train_hist),
            "vs_test_histogram": prior_fit_quality(prior.probs, test_hist),
        }
        if prior.probs is not None:
            np.save(run_dir / "prior.npy", prior.probs)
            logger.info("ARTIFACT_WRITTEN | path=prior.npy")
        logger.info(
            "PRIOR_READY | kind=%s | trainable_params=%d | vs_train=%s",
            prior.kind,
            prior.trainable_params,
            json.dumps(prior_diagnostics["vs_train_histogram"]),
        )

        model_cfg = cfg["model"]
        n_space = splits.trajectories["train"].shape[-1]
        model = KoopmanAE1D(
            n_space,
            int(model_cfg["hidden"]),
            int(model_cfg["latent"]),
            torch.Generator().manual_seed(seed),
            float(model_cfg["init_scale"]),
        ).to(device)
        n_model_params = count_trainable_parameters(model)
        logger.info("MODEL_READY | type=KoopmanAE1D | params=%d", n_model_params)

        prior_probs = (
            None
            if prior.probs is None
            else torch.as_tensor(prior.probs, dtype=torch.float32, device=device)
        )
        value_centers = torch.as_tensor(
            binning.centers, dtype=torch.float32, device=device
        )
        training = train_predictor(
            model,
            build_dataloader(cfg, "train", splits),
            build_dataloader(cfg, "val", splits),
            prior_probs,
            value_centers,
            cfg["training"],
            cfg["loss"],
            device,
        )
        if bool(cfg["output"]["save_checkpoint"]):
            torch.save(model.state_dict(), run_dir / "model_state.pt")
            logger.info(
                "CHECKPOINT_WRITTEN | path=model_state.pt | epoch=%d",
                training["best_epoch"],
            )

        evaluation = {}
        for split in ("val", "test"):
            summary, curves = evaluate_rollouts(
                model, splits.trajectories[split], cfg["evaluation"], device, split
            )
            evaluation[split] = summary
            np.savez_compressed(run_dir / f"rollout_curves_{split}.npz", **curves)
            logger.info("ARTIFACT_WRITTEN | path=rollout_curves_%s.npz", split)

        metrics = {
            "experiment": cfg["experiment"],
            "prior": prior_diagnostics,
            "loss": {key: cfg["loss"][key] for key in sorted(cfg["loss"])},
            "model_params": n_model_params,
            "seed": seed,
            "training": training,
            "evaluation": evaluation,
            "dataset": splits.info,
        }
        metrics_path = run_dir / "metrics.json"
        write_json(metrics_path, json.loads(json.dumps(metrics, default=_json_default)))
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
