"""Runtime entry point for the hybrid boson sampling-neural network reproduction.

``experiment.kind`` selects what a run does:

- ``kernel_model``: train the embedding network with a kernel (boson-sampling,
  distinguishable or partially distinguishable photons, imperfections, or the
  Gaussian control B3) over a grid of settings and repetitions (Figs. 2-4, 7-9,
  Table I quantum column, Table II);
- ``classical_baselines``: paper and fair classical baselines (Table I, B1, B2);
- ``nystrom``: Nystrom-trained models over landmark counts (Fig. 5).

A config expands to candidates: one per grid point and repetition (and landmark
count for Nystrom; one per repetition for classical baselines). Artifacts
(public contract of this reproduction):

- one candidate: ``run_dir`` is a run directory;
- several candidates: ``run_dir`` is a sweep directory holding ``sweep.log``,
  ``sweep_status.json``, ``config_snapshot.json``, ``metrics.json`` (all records
  and the summary) and one run directory per candidate under ``runs/``.

Each run directory holds:

- ``run.log``: lifecycle, ``TRAIN_EPOCH_COMPLETED`` and ``EVALUATION_COMPLETED`` lines;
- ``run_status.json``: structured status (experiment-logging contract);
- ``config_snapshot.json``: the candidate's own config (runnable on its own);
- ``metrics.json``: ``records`` (with the per-epoch history) and ``summary``;
- ``embeddings.npz`` (only when ``evaluation.save_embeddings``): network outputs
  ``train`` / ``test`` (float32).
"""

from __future__ import annotations

import copy
import itertools
import json
import logging
import math
import time
import zlib
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from runtime_lib.dtypes import dtype_label, dtype_torch

from .analysis import (
    class_pair_histograms,
    feature_adaptation_diagnostics,
    separation_summary,
)
from .baselines import paper_nn, paper_svm, tuned_nn, tuned_svm
from .data import make_split
from .experiment_logging import (
    configure_logging,
    git_state,
    sha256,
    sweep_progress,
    utc_now,
    write_json,
)
from .kernels import KernelSpec
from .mesh import n_circuit_parameters
from .svm import precomputed_accuracies, readout_accuracies, tuned_precomputed_accuracy
from .training import (
    TrainingSettings,
    compute_kernels,
    train_kernel_model,
    train_nystrom_model,
)

logger = logging.getLogger(__name__)

_REPO_ROOT = Path(__file__).resolve().parents[3]
_SCHEMA_VERSION = 1
EXPERIMENT_KINDS = ("kernel_model", "classical_baselines", "nystrom")
_GRID_FIELDS = (
    "kernel",
    "n_modes",
    "depth",
    "n_photons",
    "hidden_dims",
    "shots",
    "tbu_loss",
    "phase_noise",
    "v_hom",
)


def _as_list(value) -> list:
    return list(value) if isinstance(value, (list, tuple)) else [value]


def _require(section: dict, key: str, path: str):
    if key not in section:
        raise KeyError(f"Missing required config key '{path}.{key}'")
    return section[key]


def _repetitions(cfg: dict) -> list[int]:
    experiment = cfg["experiment"]
    if "repetitions" in experiment and experiment["repetitions"] is not None:
        return [int(value) for value in experiment["repetitions"]]
    return list(range(int(_require(experiment, "n_runs", "experiment"))))


def _precision(cfg: dict) -> tuple[torch.dtype, torch.dtype]:
    real = dtype_torch(cfg.get("dtype"))
    if real not in (torch.float32, torch.float64):
        raise ValueError(
            f"dtype must be float32 or float64, got {dtype_label(cfg.get('dtype'))!r}"
        )
    return real, (torch.complex64 if real == torch.float32 else torch.complex128)


def _depths_for(depth_setting, n_modes: int) -> list[int]:
    if depth_setting == "equal_modes":
        return [n_modes]
    return [int(value) for value in _as_list(depth_setting)]


def grid_points(cfg: dict) -> list[dict]:
    """Expand the ``model`` and ``imperfections`` sections into grid points.

    Any of ``model.kernel``, ``model.n_modes``, ``model.n_photons``,
    ``model.depth`` (or ``"equal_modes"`` for ``l = m``), ``model.hidden_dims_grid``
    and the ``imperfections`` values may be a list; points with ``n > m`` are
    skipped, as in the reference code.
    """
    model = cfg["model"]
    imperfections = cfg.get("imperfections", {})
    hidden_grid = model.get("hidden_dims_grid") or [model.get("hidden_dims", [])]
    points = []
    for (
        kernel,
        n_modes,
        n_photons,
        hidden,
        shots,
        loss,
        noise,
        v_hom,
    ) in itertools.product(
        _as_list(_require(model, "kernel", "model")),
        _as_list(_require(model, "n_modes", "model")),
        _as_list(_require(model, "n_photons", "model")),
        hidden_grid,
        _as_list(imperfections.get("shots")),
        _as_list(imperfections.get("tbu_loss", 0.0)),
        _as_list(imperfections.get("phase_noise", 0.0)),
        _as_list(imperfections.get("v_hom", 1.0)),
    ):
        for depth in _depths_for(_require(model, "depth", "model"), int(n_modes)):
            if int(n_photons) > int(n_modes):
                continue
            points.append(
                {
                    "kernel": kernel,
                    "n_modes": int(n_modes),
                    "depth": int(depth),
                    "n_photons": int(n_photons),
                    "hidden_dims": [int(width) for width in hidden],
                    "shots": None if shots is None else int(shots),
                    "tbu_loss": float(loss),
                    "phase_noise": float(noise),
                    "v_hom": float(v_hom),
                }
            )
    return points


def _label(point: dict, repetition: int) -> str:
    parts = [f"{key}={point[key]}" for key in _GRID_FIELDS if key in point]
    return " ".join(parts + [f"rep={repetition}"])


def _stable_seed(*parts) -> int:
    return (
        zlib.crc32(json.dumps(parts, sort_keys=True, default=str).encode()) & 0x7FFFFFFF
    )


def _generator(device: torch.device, seed: int) -> torch.Generator:
    return torch.Generator(device=device).manual_seed(seed)


def _training_settings(cfg: dict, hidden_dims) -> TrainingSettings:
    training, evaluation = cfg["training"], cfg["evaluation"]
    return TrainingSettings(
        hidden_dims=tuple(hidden_dims),
        epochs=int(_require(training, "epochs", "training")),
        lr=float(_require(training, "lr", "training")),
        train_block_size=int(_require(training, "block_size", "training")),
        eval_block_size=int(_require(evaluation, "block_size", "evaluation")),
        eval_every=int(_require(evaluation, "every_n_epochs", "evaluation")),
        c_value=float(_require(evaluation, "svm_c", "evaluation")),
    )


def _kernel_record(
    cfg, point, repetition, device, real_dtype, complex_dtype
) -> tuple[dict, dict]:
    data = make_split(cfg, repetition)
    seed = int(cfg["dataset"]["seed_base"]) + repetition
    spec = KernelSpec(
        kind=point["kernel"],
        n_modes=point["n_modes"],
        depth=point["depth"],
        n_photons=point["n_photons"],
        complex_dtype=complex_dtype,
        v_hom=point["v_hom"],
        tbu_loss=point["tbu_loss"],
        phase_noise=point["phase_noise"],
        shots=point["shots"],
        gamma=1.0 if point["kernel"] == "gaussian_embedding" else None,
    )
    label = _label(point, repetition)
    settings = _training_settings(cfg, point["hidden_dims"])
    logger.info(
        "DATASET_READY | %s | dataset=%s | n_train=%d | n_test=%d | d_raw=%d | classes=%d",
        label,
        data.name,
        len(data.y_train),
        len(data.y_test),
        data.n_features,
        data.n_classes,
    )
    started = time.perf_counter()
    result = train_kernel_model(
        data,
        spec,
        settings,
        seed=seed,
        device=device,
        dtype=real_dtype,
        generator=_generator(device, _stable_seed(point, repetition, seed)),
        label=label,
    )
    kernels = result["kernels"]
    y_train, y_test = data.y_train.numpy(), data.y_test.numpy()
    evaluation = cfg["evaluation"]
    final = precomputed_accuracies(
        kernels["gram_train"], y_train, kernels["gram_test"], y_test, settings.c_value
    )
    record = {
        **point,
        "dataset": data.name,
        "repetition": repetition,
        "seed": seed,
        "n_train": len(y_train),
        "n_test": len(y_test),
        "d_raw": data.n_features,
        "d_circuit": n_circuit_parameters(point["n_modes"], point["depth"]),
        "fock_dimension": math.comb(
            point["n_modes"] + point["n_photons"] - 1, point["n_photons"]
        ),
        "gamma": result["spec"].gamma,
        "test_accuracy": final["test_accuracy"],
        "train_accuracy": final["train_accuracy"],
        "final_loss": result["history"][-1]["loss"],
        "history": result["history"],
    }
    if evaluation.get("tune_c"):
        record["tuned_c"] = tuned_precomputed_accuracy(
            kernels["gram_train"],
            y_train,
            kernels["gram_test"],
            y_test,
            evaluation["tune_c"],
            seed,
        )
    if evaluation.get("readout_points"):
        record["readout"] = readout_accuracies(
            kernels["gram_train"],
            y_train,
            kernels["gram_test"],
            y_test,
            evaluation["readout_points"],
            int(evaluation.get("readout_repeats", 1)),
            settings.c_value,
            seed,
        )
    if evaluation.get("separation", True):
        separation = {}
        for split_name, gram, rows, cols, square in (
            ("train", kernels["gram_train"], y_train, y_train, True),
            ("test_vs_train", kernels["gram_test"], y_test, y_train, False),
            ("test", kernels["gram_test_test"], y_test, y_test, True),
        ):
            histograms = class_pair_histograms(gram, rows, cols, square)
            separation[split_name] = {
                "histograms": histograms,
                **separation_summary(histograms),
            }
        record["separation"] = separation
    embeddings = {
        "train": kernels["embedding_train"].float().cpu().numpy(),
        "test": kernels["embedding_test"].float().cpu().numpy(),
    }
    if evaluation.get("diagnostics", False):
        record["diagnostics"] = feature_adaptation_diagnostics(
            data.x_train.numpy(),
            data.x_test.numpy(),
            embeddings["train"].astype(np.float64),
            embeddings["test"].astype(np.float64),
            y_train,
            y_test,
            seed,
        )
    if evaluation.get("merlin_noise_eval"):
        record["merlin_noise_eval"] = _merlin_noise_evaluation(
            result, data, settings, evaluation["merlin_noise_eval"], device, real_dtype
        )
    record["seconds"] = time.perf_counter() - started
    logger.info(
        "EVALUATION_COMPLETED | %s | split=test | final_accuracy=%.6f | train_accuracy=%.6f | seconds=%.1f",
        label,
        record["test_accuracy"],
        record["train_accuracy"],
        record["seconds"],
    )
    return record, embeddings


def _merlin_noise_evaluation(
    result: dict,
    data,
    settings: TrainingSettings,
    noise_settings: list[dict],
    device: torch.device,
    real_dtype: torch.dtype,
) -> dict:
    """Re-evaluate a noise-free trained model under MerLin-native imperfections.

    The embedding network is frozen; for each setting the training and test
    Gram matrices are recomputed with a Perceval ``NoiseModel`` and a new SVM
    (same C) is fitted, so the result isolates the effect of the hardware
    noise on an already-trained kernel (evaluation-only extension, Phase 4).
    """
    spec = result["spec"]
    if spec.kind != "merlin_fidelity":
        raise ValueError(
            "evaluation.merlin_noise_eval needs model.kernel=merlin_fidelity"
        )
    y_train, y_test = data.y_train.numpy(), data.y_test.numpy()
    outcomes = {}
    for setting in noise_settings:
        name = _require(setting, "name", "evaluation.merlin_noise_eval[]")
        if "." in name or name in outcomes:
            raise ValueError(
                f"Noise-setting names must be unique and dot-free: {name!r}"
            )
        fields = tuple(
            sorted(
                (key, float(value)) for key, value in setting.items() if key != "name"
            )
        )
        noisy_spec = replace(spec, merlin_noise=fields)
        started = time.perf_counter()
        kernels = compute_kernels(
            result["network"],
            data,
            noisy_spec,
            block_size=settings.eval_block_size,
            device=device,
            dtype=real_dtype,
            generator=None,
        )
        accuracies = precomputed_accuracies(
            kernels["gram_train"],
            y_train,
            kernels["gram_test"],
            y_test,
            settings.c_value,
        )
        gram_train = kernels["gram_train"]
        off_diagonal = gram_train[~np.eye(len(gram_train), dtype=bool)]
        outcomes[name] = {
            "noise": dict(fields),
            "test_accuracy": accuracies["test_accuracy"],
            "train_accuracy": accuracies["train_accuracy"],
            "diagonal_mean": float(np.diag(gram_train).mean()),
            "off_diagonal_mean": float(off_diagonal.mean()),
            "seconds": time.perf_counter() - started,
        }
        logger.info(
            "EVALUATION_COMPLETED | merlin_noise=%s | %s | split=test | accuracy=%.6f | "
            "diagonal_mean=%.4f | seconds=%.1f",
            name,
            dict(fields),
            accuracies["test_accuracy"],
            outcomes[name]["diagonal_mean"],
            outcomes[name]["seconds"],
        )
    return outcomes


def _baseline_record(cfg, repetition, device, real_dtype) -> dict:
    data = make_split(cfg, repetition)
    seed = int(cfg["dataset"]["seed_base"]) + repetition
    baselines = cfg["baselines"]
    hidden_dim = n_circuit_parameters(
        int(cfg["model"]["n_modes"]), _baseline_depth(cfg)
    )
    logger.info(
        "DATASET_READY | rep=%d | dataset=%s | n_train=%d | n_test=%d | d_raw=%d | nn_hidden=%d",
        repetition,
        data.name,
        len(data.y_train),
        len(data.y_test),
        data.n_features,
        hidden_dim,
    )
    record = {
        "dataset": data.name,
        "repetition": repetition,
        "seed": seed,
        "nn_hidden_dim": hidden_dim,
    }
    for name in _require(baselines, "include", "baselines"):
        started = time.perf_counter()
        if name in ("paper_linear", "paper_sigmoid", "paper_rbf"):
            result = paper_svm(data, name.removeprefix("paper_"))
        elif name in ("tuned_linear", "tuned_sigmoid", "tuned_rbf"):
            kernel = name.removeprefix("tuned_")
            result = tuned_svm(data, kernel, baselines["svm_grids"][kernel], seed)
        elif name == "paper_nn":
            result = paper_nn(
                data,
                hidden_dim,
                epochs=int(baselines["paper_nn"]["epochs"]),
                lr=float(baselines["paper_nn"]["lr"]),
                seed=seed,
                device=device,
                dtype=real_dtype,
            )
        elif name == "tuned_nn":
            settings = baselines["tuned_nn"]
            result = tuned_nn(
                data,
                hidden_dim,
                lr_grid=settings["lr_grid"],
                max_epochs=int(settings["max_epochs"]),
                patience=int(settings["patience"]),
                batch_size=int(settings["batch_size"]),
                validation_fraction=float(settings["validation_fraction"]),
                seed=seed,
                device=device,
                dtype=real_dtype,
            )
        else:
            raise ValueError(f"Unknown baseline {name!r}")
        result["seconds"] = time.perf_counter() - started
        record[name] = result
        logger.info(
            "EVALUATION_COMPLETED | rep=%d | baseline=%s | split=test | accuracy=%.6f | seconds=%.1f",
            repetition,
            name,
            result["test_accuracy"],
            result["seconds"],
        )
    return record


def _baseline_depth(cfg: dict) -> int:
    depth = cfg["model"]["depth"]
    return int(cfg["model"]["n_modes"]) if depth == "equal_modes" else int(depth)


def _nystrom_records(
    cfg, point, repetition, device, real_dtype, complex_dtype
) -> list[dict]:
    data = make_split(cfg, repetition)
    seed = int(cfg["dataset"]["seed_base"]) + repetition
    spec = KernelSpec(
        kind=point["kernel"],
        n_modes=point["n_modes"],
        depth=point["depth"],
        n_photons=point["n_photons"],
        complex_dtype=complex_dtype,
    )
    settings = _training_settings(cfg, point["hidden_dims"])
    nystrom = cfg["nystrom"]
    records = []
    for n_landmarks in _require(nystrom, "landmarks", "nystrom"):
        label = f"{_label(point, repetition)} landmarks={n_landmarks}"
        logger.info(
            "DATASET_READY | %s | n_train=%d | n_test=%d",
            label,
            len(data.y_train),
            len(data.y_test),
        )
        started = time.perf_counter()
        result = train_nystrom_model(
            data,
            spec,
            settings,
            n_landmarks=int(n_landmarks),
            landmark_seed=seed * 1_000_000 + int(n_landmarks),
            eps_rel=float(nystrom.get("eps_rel", 1e-10)),
            seed=seed,
            device=device,
            dtype=real_dtype,
            label=label,
        )
        records.append(
            {
                **point,
                "dataset": data.name,
                "repetition": repetition,
                "seed": seed,
                "n_train": len(data.y_train),
                "seconds": time.perf_counter() - started,
                **result,
            }
        )
    return records


def summarize(
    records: list[dict], group_fields: tuple[str, ...], metrics: tuple[str, ...]
) -> list[dict]:
    """Mean and sample standard deviation of ``metrics`` over repetitions."""
    groups: dict[str, list[dict]] = defaultdict(list)
    for record in records:
        key = json.dumps(
            {field: record.get(field) for field in group_fields}, sort_keys=True
        )
        groups[key].append(record)
    summary = []
    for key, members in groups.items():
        entry = json.loads(key)
        entry["n_repetitions"] = len(members)
        entry["repetitions"] = [member["repetition"] for member in members]
        for metric in metrics:
            values = [_lookup(member, metric) for member in members]
            values = [value for value in values if value is not None]
            if values:
                entry[f"{metric}_mean"] = float(np.mean(values))
                entry[f"{metric}_std"] = (
                    float(np.std(values, ddof=1)) if len(values) > 1 else None
                )
                entry[f"{metric}_values"] = values
        summary.append(entry)
    return summary


def _lookup(record: dict, dotted: str):
    value = record
    for part in dotted.split("."):
        if not isinstance(value, dict) or part not in value:
            return None
        value = value[part]
    return value


_SUMMARY_FIELDS = {
    "kernel_model": (
        ("dataset",) + _GRID_FIELDS,
        (
            "test_accuracy",
            "train_accuracy",
            "final_loss",
            "tuned_c.test_accuracy",
            "separation.train.jsd",
            "separation.test.jsd",
            "separation.train.n_readout_eps0.1",
            "diagnostics.mi_mean_raw",
            "diagnostics.mi_mean_embedded",
            "diagnostics.mse_reconstruction",
            "diagnostics.linear_svm_raw",
            "diagnostics.linear_svm_embedded",
        ),
    ),
    "nystrom": (
        ("dataset", "n_photons", "n_modes", "depth", "n_landmarks"),
        ("test_accuracy",),
    ),
}


def summarize_records(cfg: dict, records: list[dict]) -> list[dict]:
    """Summary over repetitions with the grouping used for each experiment kind."""
    kind = cfg["experiment"]["kind"]
    if kind == "classical_baselines":
        return summarize(
            records,
            ("dataset",),
            tuple(f"{name}.test_accuracy" for name in cfg["baselines"]["include"]),
        )
    group_fields, metrics = _SUMMARY_FIELDS[kind]
    noise_settings = cfg.get("evaluation", {}).get("merlin_noise_eval") or []
    metrics = metrics + tuple(
        f"merlin_noise_eval.{setting['name']}.{metric}"
        for setting in noise_settings
        for metric in ("test_accuracy", "train_accuracy", "diagonal_mean")
    )
    return summarize(records, group_fields, metrics)


def candidates(cfg: dict) -> list[dict]:
    """Every independent run of a config: one per grid point and repetition.

    A Nystrom candidate also fixes its landmark count, and a classical-baseline
    candidate is one repetition. Each candidate becomes its own run directory,
    so ``run.log`` holds exactly one dataset construction and one training.
    """
    kind = _require(cfg["experiment"], "kind", "experiment")
    if kind not in EXPERIMENT_KINDS:
        raise ValueError(
            f"experiment.kind must be one of {EXPERIMENT_KINDS}, got {kind!r}"
        )
    repetitions = _repetitions(cfg)
    if kind == "classical_baselines":
        return [{"repetition": repetition} for repetition in repetitions]
    units = []
    for point in grid_points(cfg):
        for repetition in repetitions:
            if kind == "nystrom":
                for n_landmarks in _require(cfg["nystrom"], "landmarks", "nystrom"):
                    units.append(
                        {
                            **point,
                            "repetition": repetition,
                            "n_landmarks": int(n_landmarks),
                        }
                    )
            else:
                units.append({**point, "repetition": repetition})
    return units


def candidate_config(cfg: dict, candidate: dict) -> dict:
    """Config that runs exactly ``candidate`` when passed to the runner on its own."""
    # deepcopy, not a JSON round trip: cfg["dtype"] is a resolved DtypeSpec.
    single = copy.deepcopy(cfg)
    single["experiment"]["repetitions"] = [candidate["repetition"]]
    if cfg["experiment"]["kind"] == "classical_baselines":
        return single
    model = single["model"]
    for key in ("kernel", "n_modes", "depth", "n_photons", "hidden_dims"):
        model[key] = candidate[key]
    model.pop("hidden_dims_grid", None)
    imperfections = single.setdefault("imperfections", {})
    for key in ("shots", "tbu_loss", "phase_noise", "v_hom"):
        imperfections[key] = candidate[key]
    if "n_landmarks" in candidate:
        single["nystrom"]["landmarks"] = [candidate["n_landmarks"]]
    return single


def _candidate_slug(index: int, candidate: dict) -> str:
    keys = (
        "kernel",
        "n_modes",
        "depth",
        "n_photons",
        "shots",
        "tbu_loss",
        "phase_noise",
        "v_hom",
        "n_landmarks",
    )
    short = {
        "kernel": "k",
        "n_modes": "m",
        "depth": "l",
        "n_photons": "n",
        "shots": "shots",
        "tbu_loss": "loss",
        "phase_noise": "phase",
        "v_hom": "vhom",
        "n_landmarks": "lm",
    }
    parts = [f"c{index:04d}"]
    for key in keys:
        if key in candidate:
            value = candidate[key]
            if key == "kernel":
                value = {
                    "boson_indistinguishable": "ind",
                    "boson_distinguishable": "dis",
                    "boson_partial": "par",
                    "gaussian_embedding": "gau",
                    "merlin_fidelity": "mer",
                }[value]
            parts.append(f"{short[key]}{value}")
    if candidate.get("hidden_dims"):
        parts.append("h" + "x".join(str(width) for width in candidate["hidden_dims"]))
    parts.append(f"r{candidate['repetition']}")
    return "_".join(parts)


def _initial_status(
    cfg: dict, run_dir: Path, candidate: dict, sweep_id: str | None
) -> dict:
    dataset = cfg["dataset"]
    return {
        "schema_version": _SCHEMA_VERSION,
        "run_id": run_dir.name,
        "sweep_id": sweep_id,
        "candidate": candidate,
        "seed": int(dataset["seed_base"]) + int(candidate["repetition"]),
        "repetition": int(candidate["repetition"]),
        "status": "RUNNING",
        "started_at": utc_now(),
        "completed_at": None,
        "code": git_state(_REPO_ROOT),
        "dataset": {
            "name": dataset["name"],
            "splits": {
                "test_portion": dataset["test_portion"],
                "seed_base": dataset["seed_base"],
                "rule": "reference data_loader.py (commit 4d425bf)",
            },
            "preprocessing": "min-max over the full dataset (UCI) or pixels/255 (images)",
            "subset": dataset.get("n_samples") or "full dataset",
        },
        # Reported accuracies are final-epoch test accuracies; no checkpoint or
        # hyperparameter is selected on the test split.
        "selection": {
            "name": "test_accuracy (reporting only, no selection)",
            "direction": "maximize",
            "split": "test",
            "checkpoint": "final epoch",
        },
        "log_path": "run.log",
        "config_path": "config_snapshot.json",
        "config_sha256": None,
        "metrics_path": "metrics.json",
        "metrics_sha256": None,
        "error": None,
    }


def run_candidate(
    cfg: dict, run_dir: Path, candidate: dict, sweep_id: str | None = None
) -> list[dict]:
    """Run one candidate and write its run evidence to ``run_dir``.

    Parameters
    ----------
    cfg : dict
        Config of this candidate alone (see :func:`candidate_config`).
    run_dir : pathlib.Path
        Run directory; receives ``run.log``, ``run_status.json``,
        ``config_snapshot.json``, ``metrics.json`` and optionally ``embeddings.npz``.
    candidate : dict
        Grid values and repetition of the candidate.
    sweep_id : str or None
        Coordinating sweep, if any. Default value is None.

    Returns
    -------
    list of dict
        The candidate's metric records.
    """
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    configure_logging(run_dir / "run.log")
    config_path = run_dir / "config_snapshot.json"
    config_path.write_text(json.dumps(cfg, indent=2, default=str), encoding="utf-8")
    kind = cfg["experiment"]["kind"]
    repetition = int(candidate["repetition"])
    status = _initial_status(cfg, run_dir, candidate, sweep_id)
    status["config_sha256"] = sha256(config_path)
    write_json(run_dir / "run_status.json", status)

    try:
        device = torch.device(cfg["device"])
        real_dtype, complex_dtype = _precision(cfg)
        logger.info(
            "RUN_STARTED | run_id=%s | sweep_id=%s | kind=%s | dataset=%s | candidate=%s | "
            "device=%s | dtype=%s",
            run_dir.name,
            sweep_id,
            kind,
            cfg["dataset"]["name"],
            json.dumps(candidate, sort_keys=True),
            device,
            real_dtype,
        )
        if device.type == "cuda":
            logger.info("DEVICE | %s", torch.cuda.get_device_name(device))
        embeddings: dict[str, np.ndarray] = {}
        if kind == "kernel_model":
            (point,) = grid_points(cfg)
            record, embedded = _kernel_record(
                cfg, point, repetition, device, real_dtype, complex_dtype
            )
            if cfg["evaluation"].get("save_embeddings", False):
                embeddings = {"train": embedded["train"], "test": embedded["test"]}
            records = [record]
        elif kind == "classical_baselines":
            records = [_baseline_record(cfg, repetition, device, real_dtype)]
        else:
            (point,) = grid_points(cfg)
            records = _nystrom_records(
                cfg, point, repetition, device, real_dtype, complex_dtype
            )

        if embeddings:
            np.savez_compressed(run_dir / "embeddings.npz", **embeddings)
            logger.info(
                "ARTIFACT_WRITTEN | path=embeddings.npz | arrays=%d", len(embeddings)
            )
        metrics = {
            "kind": kind,
            "records": records,
            "summary": summarize_records(cfg, records),
        }
        write_json(run_dir / "metrics.json", metrics)
        status["metrics_sha256"] = sha256(run_dir / "metrics.json")
        logger.info("METRICS_WRITTEN | path=metrics.json | records=%d", len(records))
        status.update(status="COMPLETED", completed_at=utc_now())
        write_json(run_dir / "run_status.json", status)
        logger.info("RUN_COMPLETED | run_id=%s", run_dir.name)
        return records
    except Exception as exc:
        status.update(
            status="FAILED",
            completed_at=utc_now(),
            error={"type": type(exc).__name__, "message": str(exc)},
        )
        write_json(run_dir / "run_status.json", status)
        logger.exception("RUN_FAILED | run_id=%s", run_dir.name)
        raise


def _sweep_logger(sweep_dir: Path) -> logging.Logger:
    # The coordinator logs only to sweep.log (and the console). Candidate runs
    # reconfigure the root logger for their own run.log, which does not touch
    # this non-propagating logger.
    sweep_logger = logging.getLogger("hybrid_boson_sampling_neural_network.sweep")
    for handler in list(sweep_logger.handlers):
        sweep_logger.removeHandler(handler)
        handler.close()
    formatter = logging.Formatter(
        "%(asctime)sZ [%(levelname)s] %(message)s", datefmt="%Y-%m-%dT%H:%M:%S"
    )
    formatter.converter = time.gmtime
    for handler in (
        logging.FileHandler(sweep_dir / "sweep.log", encoding="utf-8"),
        logging.StreamHandler(),
    ):
        handler.setFormatter(formatter)
        sweep_logger.addHandler(handler)
    sweep_logger.setLevel(logging.INFO)
    sweep_logger.propagate = False
    return sweep_logger


def run_sweep(cfg: dict, sweep_dir: Path, units: list[dict]) -> None:
    """Coordinate one run per candidate under ``sweep_dir/runs/``.

    Writes ``sweep.log``, ``sweep_status.json``, ``config_snapshot.json`` and
    ``metrics.json`` (all records and the summary over repetitions) to
    ``sweep_dir``. There is no hyperparameter selection: every candidate is a
    reported point of a figure or table, so ``selected_candidates`` stays empty.
    A failed candidate is recorded and the sweep continues; the sweep then ends
    ``PARTIAL`` and the call raises after the evidence is written.
    """
    sweep_dir = Path(sweep_dir)
    sweep_id = sweep_dir.name
    sweep_logger = _sweep_logger(sweep_dir)
    (sweep_dir / "config_snapshot.json").write_text(
        json.dumps(cfg, indent=2, default=str), encoding="utf-8"
    )
    status = {
        "schema_version": _SCHEMA_VERSION,
        "sweep_id": sweep_id,
        "status": "RUNNING",
        "started_at": utc_now(),
        "completed_at": None,
        "code": git_state(_REPO_ROOT),
        "expected_runs": len(units),
        "runs": [],
        "summary_path": "metrics.json",
        "selected_candidates": [],
        "error": None,
    }
    write_json(sweep_dir / "sweep_status.json", status)
    sweep_logger.info(
        "SWEEP_STARTED | sweep_id=%s | experiment=%s | kind=%s | expected_runs=%d",
        sweep_id,
        cfg["experiment"].get("name", "unnamed"),
        cfg["experiment"]["kind"],
        len(units),
    )
    records: list[dict] = []
    failures = 0
    try:
        for index, candidate in enumerate(units):
            slug = _candidate_slug(index, candidate)
            relative = Path("runs") / slug
            entry = {
                "run_id": slug,
                "candidate": candidate,
                "seed": int(cfg["dataset"]["seed_base"]) + int(candidate["repetition"]),
                "repetition": int(candidate["repetition"]),
                "status": "RUNNING",
                "run_dir": relative.as_posix(),
                "run_log": (relative / "run.log").as_posix(),
                "run_status": (relative / "run_status.json").as_posix(),
                "config_path": (relative / "config_snapshot.json").as_posix(),
                "metrics_path": (relative / "metrics.json").as_posix(),
            }
            status["runs"].append(entry)
            write_json(sweep_dir / "sweep_status.json", status)
            sweep_logger.info(
                "CANDIDATE_STARTED | run_id=%s | candidate=%s",
                slug,
                json.dumps(candidate, sort_keys=True),
            )
            try:
                records.extend(
                    run_candidate(
                        candidate_config(cfg, candidate),
                        sweep_dir / relative,
                        candidate,
                        sweep_id,
                    )
                )
            except Exception as exc:
                failures += 1
                entry["status"] = "FAILED"
                sweep_logger.info(
                    "CANDIDATE_FAILED | run_id=%s | error=%s: %s",
                    slug,
                    type(exc).__name__,
                    exc,
                )
            else:
                entry["status"] = "COMPLETED"
                sweep_logger.info(
                    "CANDIDATE_COMPLETED | run_id=%s | metrics=%s",
                    slug,
                    entry["metrics_path"],
                )
            write_json(sweep_dir / "sweep_status.json", status)
            sweep_logger.info("SWEEP_PROGRESS | %s", sweep_progress(status))

        write_json(
            sweep_dir / "metrics.json",
            {
                "kind": cfg["experiment"]["kind"],
                "records": records,
                "summary": summarize_records(cfg, records),
            },
        )
        status.update(
            status="COMPLETED" if failures == 0 else "PARTIAL", completed_at=utc_now()
        )
        write_json(sweep_dir / "sweep_status.json", status)
        sweep_logger.info(
            "%s | summary=metrics.json | selected=none (reporting sweep) | completed=%d | failed=%d",
            "SWEEP_COMPLETED" if failures == 0 else "SWEEP_PARTIAL",
            len(units) - failures,
            failures,
        )
    except Exception as exc:
        status.update(
            status="FAILED",
            completed_at=utc_now(),
            error={"type": type(exc).__name__, "message": str(exc)},
        )
        write_json(sweep_dir / "sweep_status.json", status)
        sweep_logger.exception("SWEEP_FAILED | sweep_id=%s", sweep_id)
        raise
    finally:
        # Hand the root logger back to the sweep directory, so the shared
        # runtime's closing lines do not land in the last candidate's run.log.
        configure_logging(sweep_dir / "run.log")
    if failures:
        raise RuntimeError(
            f"Sweep {sweep_id}: {failures} of {len(units)} candidates failed"
        )


def train_and_evaluate(cfg: dict, run_dir: Path) -> None:
    """Run the configured experiment and write the evidence files.

    A config with one candidate (one grid point and one repetition) writes a
    single run to ``run_dir``. A config with several candidates turns
    ``run_dir`` into a sweep directory with one run per candidate under
    ``run_dir/runs/`` (see :func:`run_sweep`).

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
        If a configuration value is invalid.
    """
    run_dir = Path(run_dir)
    units = candidates(cfg)
    if not units:
        raise ValueError(
            "The config expands to no candidate (check n_photons <= n_modes)"
        )
    if len(units) == 1:
        run_candidate(candidate_config(cfg, units[0]), run_dir, units[0])
    else:
        run_sweep(cfg, run_dir, units)
