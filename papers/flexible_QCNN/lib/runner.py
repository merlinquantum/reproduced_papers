"""Runtime entry point for the flexible-stride QCNN reproduction (arXiv 2412.00645).

``cfg["experiment"]`` selects one of the four experiments in LOG.md:

* ``circuit_correctness``: the gate-level Qiskit circuits against the
  analytic QCNNFS model (claim C1).
* ``table3_stride_accuracy``: Table III accuracies at three stride settings
  (claims C2, C3). The ``original`` variant evaluates QCNNFS; the
  ``classical`` variant evaluates the added baselines.
* ``fig6_cpnn_vs_ccnn``: Fig. 6 loss curves of the CPNN and CCNN (claim C6).
* ``resource_audit``: qubit counts of the built circuits against Tables I and
  II (claims C4, C5).

Phase 4 MerLin adaptation (LOG.md, "Phase 4 Adaptation Plan"):

* ``photonic_stride_accuracy`` (variant ``merlin``): the photonic QCNN of
  ``lib/photonic_qcnn.py`` on the Table III task at conv strides 1 and 2.
* ``noise_size_scaling`` (variants ``merlin`` and ``classical``): accuracy of
  a size ladder of photonic QCNNs or classical CNNs under fresh Gaussian pixel
  noise, to find the smallest model reaching the target accuracy per sigma.
  ``sweep.shard`` ("i/n") runs every n-th planned candidate so shards can run
  in parallel; ``utils/merge_shards.py`` recombines them.

Single runs (``circuit_correctness``, ``resource_audit``) write ``run.log``,
``run_status.json`` and ``metrics.json`` to ``run_dir``. Sweeps
(``table3_stride_accuracy``, ``fig6_cpnn_vs_ccnn``) write ``sweep.log``,
``sweep_status.json`` and ``summary.json`` there, and one complete run
directory per candidate under ``run_dir/candidates/``.
``config_snapshot.json`` in ``run_dir`` is written by the shared runtime.
"""

from __future__ import annotations

import copy
import csv
import json
import logging
import statistics
import sys
import zlib
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from . import circuits
from .data import load_split
from .experiment_logging import (
    configure_logging,
    git_state,
    sha256,
    sweep_progress,
    utc_now,
    write_json,
)
from .models import (
    ChannelConvPoolNet,
    ConvConvNet,
    ConvPoolNet,
    GaussianPixelNoise,
    LogisticRegression,
    count_parameters,
    evaluate,
    train_with_lr_selection,
)
from .photonic_qcnn import PhotonicQCNN
from .qcnnfs import (
    QCNNFSGeometry,
    conv_features,
    conv_good_probability,
    fc_amplitude_weights,
    fc_probabilities,
    pool_good_probability,
    qae_outcome_distribution,
    qcnnfs_forward,
    window_sums,
)
from .resources import audit_row

logger = logging.getLogger(__name__)

STATUS_SCHEMA_VERSION = 1
REPO_ROOT = Path(__file__).resolve().parents[3]
EXPERIMENTS = (
    "circuit_correctness",
    "table3_stride_accuracy",
    "fig6_cpnn_vs_ccnn",
    "resource_audit",
    "photonic_stride_accuracy",
    "noise_size_scaling",
)
# Table III of arXiv 2412.00645 v1: accuracy (%) on 128 MNIST test images.
PAPER_TABLE3 = {
    "6-9": {"1-1": 89.06, "1-2": 88.28, "2-1": 96.88},
    "3-6": {"1-1": 92.97, "1-2": 89.84, "2-1": 89.84},
}
PREPROCESSING = (
    "bilinear 28x28 -> {side}x{side} (antialias per config), Frobenius normalisation"
)


def _pair_key(pair) -> str:
    return f"{pair[0]}-{pair[1]}"


def _stride_key(stride) -> str:
    return f"{stride[0]}-{stride[1]}"


def _require(cfg: dict, dotted: str):
    node = cfg
    for part in dotted.split("."):
        if not isinstance(node, dict) or part not in node:
            raise KeyError(f"Missing required config key '{dotted}'")
        node = node[part]
    return node


def _stride_settings(cfg: dict) -> list[list[int]]:
    """Stride settings, or the single pair set by ``--stride``/``--pool-stride``."""
    conv_stride = cfg["model"].get("conv_stride")
    pool_stride = cfg["model"].get("pool_stride")
    if conv_stride is None and pool_stride is None:
        return [list(s) for s in _require(cfg, "model.stride_settings")]
    if conv_stride is None or pool_stride is None:
        raise ValueError("--stride and --pool-stride must be given together.")
    return [[conv_stride, pool_stride]]


def _learning_rates(cfg: dict) -> list[float]:
    override = cfg["training"].get("lr")
    return (
        [override] if override is not None else list(_require(cfg, "training.lr_grid"))
    )


def _pair_cfg(cfg: dict, pair) -> dict:
    pair_cfg = dict(cfg)
    pair_cfg["dataset"] = {**cfg["dataset"], "classes": list(pair)}
    return pair_cfg


def _load_pair(
    cfg: dict, pair, seed: int, device, splits, normalize: bool = True
) -> dict:
    pair_cfg = _pair_cfg(cfg, pair)
    data = {}
    for split in splits:
        x, y = load_split(pair_cfg, split, seed, normalize=normalize)
        data[split] = (x.to(device), y.to(device))
    return data


def _dataset_status(cfg: dict, splits) -> dict:
    dataset = cfg["dataset"]
    return {
        "name": dataset["name"],
        "splits": list(splits),
        "preprocessing": (
            PREPROCESSING.format(side=dataset["image_size"])
            + f"; antialias={dataset['antialias']}"
        ),
        "subset": {
            "pairs": dataset["pairs"],
            "test_subset_size": dataset["test_subset_size"],
            "val_fraction": dataset["val_fraction"],
            "split_seed": dataset["split_seed"],
        },
    }


def _summarize(records: list[dict], keys: tuple[str, ...], metric: str) -> list[dict]:
    """Mean, sample std and count of ``metric`` over seeds for each group."""
    groups: dict[tuple, list[float]] = defaultdict(list)
    for record in records:
        groups[tuple(record[k] for k in keys)].append(record[metric])
    summary = []
    for group, values in groups.items():
        summary.append(
            {
                **dict(zip(keys, group)),
                "metric": metric,
                "mean": statistics.fmean(values),
                "std": statistics.stdev(values) if len(values) > 1 else 0.0,
                "n": len(values),
                "values": values,
            }
        )
    return summary


# ---------------------------------------------------------------- experiments


# ---------------------------------------------------------------- sweep candidates
#
# The logging contract allows one dataset and one trained model per run
# directory. Table III and Fig. 6 therefore run as sweeps: every
# (pair, seed, stride or architecture) candidate is its own run under
# ``<run_dir>/candidates/<run_id>/``, and the coordinator aggregates them into
# ``<run_dir>/summary.json``.

SWEEP_EXPERIMENTS = (
    "table3_stride_accuracy",
    "fig6_cpnn_vs_ccnn",
    "photonic_stride_accuracy",
    "noise_size_scaling",
)


def expand_candidates(cfg: dict) -> list[dict]:
    """List the sweep candidates of a Table III or Fig. 6 configuration.

    Parameters
    ----------
    cfg : dict
        Resolved configuration with ``experiment``, ``variant``,
        ``dataset.pairs`` and ``seeds``.

    Returns
    -------
    list of dict
        One dict per run with ``pair``, ``seed`` and ``model``, plus
        ``stride`` (Table III) or ``activation`` (Fig. 6).

    Raises
    ------
    ValueError
        If the experiment is not a sweep experiment or the variant is unknown.
    """
    experiment = _require(cfg, "experiment")
    pairs = _require(cfg, "dataset.pairs")
    seeds = _require(cfg, "seeds")
    candidates: list[dict] = []
    if experiment == "table3_stride_accuracy":
        variant = _require(cfg, "variant")
        if variant not in ("original", "classical"):
            raise ValueError(
                f"table3_stride_accuracy variant must be original or classical, got {variant!r}"
            )
        if variant == "original":
            cpnn = "linear_cpnn"
        else:
            cpnn = f"{_require(cfg, 'model.baseline_activation')}_cpnn"
        for pair in pairs:
            for seed in seeds:
                if variant == "classical":
                    candidates.append(
                        {"pair": list(pair), "seed": seed, "model": "logistic"}
                    )
                for stride in _stride_settings(cfg):
                    candidates.append(
                        {
                            "pair": list(pair),
                            "seed": seed,
                            "model": cpnn,
                            "stride": list(stride),
                        }
                    )
    elif experiment == "fig6_cpnn_vs_ccnn":
        for pair in pairs:
            for seed in seeds:
                for activation in _require(cfg, "fig6.activations"):
                    for arch in ("cpnn", "ccnn"):
                        candidates.append(
                            {
                                "pair": list(pair),
                                "seed": seed,
                                "model": arch,
                                "activation": activation,
                            }
                        )
    elif experiment == "photonic_stride_accuracy":
        for pair in pairs:
            for seed in seeds:
                for stride in _stride_settings(cfg):
                    candidates.append(
                        {
                            "pair": list(pair),
                            "seed": seed,
                            "model": "photonic_qcnn",
                            "stride": list(stride),
                        }
                    )
    elif experiment == "noise_size_scaling":
        variant = _require(cfg, "variant")
        sizes = _noise_scaling_sizes(cfg, variant)
        for pair in pairs:
            for sigma in _require(cfg, "noise.sigmas"):
                for seed in seeds:
                    for size in sizes:
                        candidates.append(
                            {"pair": list(pair), "seed": seed, "sigma": sigma, **size}
                        )
    else:
        raise ValueError(f"{experiment!r} is not a sweep experiment")
    return candidates


def _noise_scaling_sizes(cfg: dict, variant: str) -> list[dict]:
    """The model-size ladder of one noise_size_scaling variant, in config order."""
    if variant == "merlin":
        return [
            {"model": "photonic_qcnn", "kernel": kernel, "pool": pool}
            for pool in _require(cfg, "model.pool_sizes")
            for kernel in _require(cfg, "model.kernel_sizes")
        ]
    if variant == "classical":
        sizes = [
            {"model": "cnn", "kernel": kernel, "channels": channels}
            for kernel in _require(cfg, "model.kernel_sizes")
            for channels in _require(cfg, "model.channels")
        ]
        if _require(cfg, "model.include_logistic"):
            sizes.append({"model": "logistic"})
        return sizes
    raise ValueError(
        f"noise_size_scaling variant must be merlin or classical, got {variant!r}"
    )


def shard_candidates(candidates: list[dict], shard: str | None) -> list[dict]:
    """Keep every n-th candidate for shard ``"i/n"`` (0-based ``i``); all if None.

    Raises
    ------
    ValueError
        If ``shard`` is not of the form ``"i/n"`` with ``0 <= i < n``.
    """
    if shard is None:
        return candidates
    try:
        index, count = (int(part) for part in str(shard).split("/"))
    except ValueError as exc:
        raise ValueError(f"sweep.shard must look like 'i/n', got {shard!r}") from exc
    if not 0 <= index < count:
        raise ValueError(f"sweep.shard needs 0 <= i < n, got {shard!r}")
    return [c for position, c in enumerate(candidates) if position % count == index]


def candidate_run_id(candidate: dict) -> str:
    """Directory-safe run ID such as ``pair6-9_seed0_linear_cpnn_stride1-2``."""
    parts = [
        f"pair{_pair_key(candidate['pair'])}",
        f"seed{candidate['seed']}",
        candidate["model"],
    ]
    if "stride" in candidate:
        parts.append(f"stride{_stride_key(candidate['stride'])}")
    if "activation" in candidate:
        parts.append(f"act-{candidate['activation']}")
    for key, prefix in (("kernel", "k"), ("pool", "p"), ("channels", "c")):
        if key in candidate:
            parts.append(f"{prefix}{candidate[key]}")
    if "sigma" in candidate:
        parts.append(f"sigma{candidate['sigma']:g}")
    return "_".join(parts)


def _log_evaluation(records: list[dict], **record) -> None:
    records.append(record)
    logger.info(
        "EVALUATION_COMPLETED | %s",
        " | ".join(f"{key}={value}" for key, value in record.items()),
    )


def run_table3_candidate(
    cfg: dict, candidate: dict, status: dict, run_dir: Path, on_epoch=None
) -> dict:
    """Train and evaluate one Table III candidate.

    ``linear_cpnn`` is the paper's model: a bias-free, activation-free CPNN
    trained classically and then evaluated as QCNNFS over the QAE-precision
    and shot grid. ``<activation>_cpnn`` (a CPNN with biases and the
    ``model.baseline_activation`` nonlinearity) and ``logistic`` (with the
    majority-class rule) are the added classical baselines.
    """
    dtype = cfg["dtype"].torch
    device = torch.device(cfg["device"])
    pair, seed, model_name = candidate["pair"], candidate["seed"], candidate["model"]
    image_side = _require(cfg, "dataset.image_size")
    kernel_size = _require(cfg, "model.kernel_size")
    pool_size = _require(cfg, "model.pool_size")
    epochs = _require(cfg, "training.epochs")
    batch_size = _require(cfg, "training.batch_size")
    learning_rates = _learning_rates(cfg)
    eval_splits = _require(cfg, "evaluation.splits")
    splits = ["train", "val", *eval_splits]
    status["dataset"] = _dataset_status(cfg, splits)

    data = _load_pair(cfg, pair, seed, device, splits)
    logger.info(
        "DATASET_READY | pair=%s | seed=%d | %s",
        _pair_key(pair),
        seed,
        " | ".join(f"{s}={data[s][0].shape[0]}" for s in splits),
    )
    train, val = data["train"], data["val"]
    stride = candidate.get("stride")
    stride_key = _stride_key(stride) if stride else "n/a"
    tag = f"model={model_name} | pair={_pair_key(pair)} | stride={stride_key} | seed={seed}"
    base = {"pair": _pair_key(pair), "stride": stride_key, "seed": seed}

    if model_name == "logistic":

        def build():
            return LogisticRegression(image_side, 2).to(device, dtype)

    elif model_name.endswith("_cpnn"):
        linear = model_name == "linear_cpnn"
        activation = "none" if linear else model_name.removesuffix("_cpnn")

        def build():
            return ConvPoolNet(
                image_side,
                kernel_size,
                stride[0],
                pool_size,
                stride[1],
                2,
                activation=activation,
                bias=not linear,
            ).to(device, dtype)

    else:
        raise ValueError(f"Unknown Table III model {model_name!r}")

    logger.info(
        "TRAINING_STARTED | %s | epochs=%d | optimizer=adam | lrs=%s",
        tag,
        epochs,
        learning_rates,
    )
    best, lr_candidates = train_with_lr_selection(
        build, train, val, learning_rates, epochs, batch_size, seed, tag, on_epoch
    )
    n_params = count_parameters(best.model)
    records: list[dict] = []
    for split in eval_splits:
        logger.info("EVALUATION_STARTED | %s | split=%s", tag, split)
        _log_evaluation(
            records,
            **base,
            model=model_name,
            split=split,
            accuracy=evaluate(best.model, *data[split])[1],
            qae_bits="n/a",
            shots="n/a",
            parameters=n_params,
        )

    if model_name == "logistic":
        majority = int(train[1].double().mean().item() >= 0.5)
        for split in eval_splits:
            logger.info("EVALUATION_STARTED | model=majority | split=%s", split)
            _log_evaluation(
                records,
                **base,
                model="majority",
                split=split,
                accuracy=(data[split][1] == majority).double().mean().item(),
                qae_bits="n/a",
                shots="n/a",
                parameters=0,
            )

    if model_name == "linear_cpnn":
        # QCNNFS with the trained weights (no bias, no activation).
        kernel = best.model.conv.weight.detach().cpu()[0, 0]
        fc_weight = best.model.fc.weight.detach().cpu()
        geometry = QCNNFSGeometry(
            image_side, kernel_size, stride[0], pool_size, stride[1], 2
        )
        for split in eval_splits:
            images, targets = (t.cpu() for t in data[split])
            with torch.no_grad():
                classical_pred = best.model(data[split][0]).argmax(1).cpu()
            for qae_bits in _require(cfg, "quantum.qae_bits_grid"):
                for shots in _require(cfg, "quantum.shots_grid"):
                    logger.info(
                        "EVALUATION_STARTED | model=qcnnfs | split=%s | qae_bits=%s | shots=%s",
                        split,
                        qae_bits,
                        shots,
                    )
                    # crc32 of the setting: stable across processes, unlike
                    # Python's salted hash() of strings.
                    setting = f"{seed}|{qae_bits}|{shots}|{split}|{stride_key}|{_pair_key(pair)}"
                    generator = torch.Generator().manual_seed(
                        zlib.crc32(setting.encode())
                    )
                    out = qcnnfs_forward(
                        images, kernel, fc_weight, geometry, qae_bits, shots, generator
                    )
                    _log_evaluation(
                        records,
                        **base,
                        model="qcnnfs",
                        split=split,
                        accuracy=(out.predictions == targets).double().mean().item(),
                        qae_bits="exact" if qae_bits is None else qae_bits,
                        shots="exact" if shots is None else shots,
                        agreement_with_classical=(out.predictions == classical_pred)
                        .double()
                        .mean()
                        .item(),
                        parameters=n_params,
                    )

    return {
        "experiment": "table3_stride_accuracy",
        "candidate": candidate,
        "selected_lr": best.learning_rate,
        "lr_candidates": lr_candidates,
        "records": records,
    }


_LOSS_COLUMNS = [
    "pair",
    "model",
    "activation",
    "seed",
    "lr",
    "epoch",
    "train_loss",
    "val_loss",
]


def run_fig6_candidate(
    cfg: dict, candidate: dict, status: dict, run_dir: Path, on_epoch=None
) -> dict:
    """Train one Fig. 6 architecture and write its ``losses.csv``.

    CPNN is conv(s=1) -> average pool(N', s'=1) -> FC; CCNN is
    conv(s=1) -> conv(s=1) -> FC. Both use biases and the candidate's
    activation, with matched data, optimiser, learning-rate grid and epochs.
    """
    dtype = cfg["dtype"].torch
    device = torch.device(cfg["device"])
    pair, seed = candidate["pair"], candidate["seed"]
    arch, activation = candidate["model"], candidate["activation"]
    image_side = _require(cfg, "dataset.image_size")
    kernel_size = _require(cfg, "model.kernel_size")
    pool_size = _require(cfg, "model.pool_size")
    epochs = _require(cfg, "training.epochs")
    batch_size = _require(cfg, "training.batch_size")
    learning_rates = _learning_rates(cfg)
    splits = ["train", "val", "test"]
    status["dataset"] = _dataset_status(cfg, splits)

    data = _load_pair(cfg, pair, seed, device, splits)
    logger.info(
        "DATASET_READY | pair=%s | seed=%d | train=%d | val=%d | test=%d",
        _pair_key(pair),
        seed,
        *(data[s][0].shape[0] for s in splits),
    )
    if arch == "cpnn":

        def build():
            return ConvPoolNet(
                image_side, kernel_size, 1, pool_size, 1, 2, activation, True
            ).to(device, dtype)

    elif arch == "ccnn":

        def build():
            return ConvConvNet(image_side, kernel_size, 1, 1, 2, activation, True).to(
                device, dtype
            )

    else:
        raise ValueError(f"Unknown Fig. 6 architecture {arch!r}")

    tag = (
        f"model={arch} | activation={activation} | pair={_pair_key(pair)} | seed={seed}"
    )
    logger.info("TRAINING_STARTED | %s | epochs=%d | optimizer=adam", tag, epochs)
    best, lr_candidates = train_with_lr_selection(
        build,
        data["train"],
        data["val"],
        learning_rates,
        epochs,
        batch_size,
        seed,
        tag,
        on_epoch,
    )
    loss_rows = [
        [_pair_key(pair), arch, activation, seed, best.learning_rate, epoch, tr, va]
        for epoch, (tr, va) in enumerate(zip(best.train_loss, best.val_loss), 1)
    ]
    losses_path = run_dir / "losses.csv"
    _write_csv(losses_path, _LOSS_COLUMNS, loss_rows)
    logger.info(
        "ARTIFACT_WRITTEN | path=%s | rows=%d", losses_path.name, len(loss_rows)
    )

    logger.info("EVALUATION_STARTED | %s | split=test", tag)
    test_loss, test_acc = evaluate(best.model, *data["test"])
    records: list[dict] = []
    _log_evaluation(
        records,
        pair=_pair_key(pair),
        model=arch,
        activation=activation,
        seed=seed,
        split="test",
        selected_lr=best.learning_rate,
        parameters=count_parameters(best.model),
        final_train_loss=best.train_loss[-1],
        final_val_loss=best.val_loss[-1],
        train_val_gap=best.val_loss[-1] - best.train_loss[-1],
        test_loss=test_loss,
        test_accuracy=test_acc,
    )
    return {
        "experiment": "fig6_cpnn_vs_ccnn",
        "candidate": candidate,
        "selected_lr": best.learning_rate,
        "lr_candidates": lr_candidates,
        "losses_path": losses_path.name,
        "records": records,
        "loss_rows": loss_rows,
    }


def _photonic_hardware_record(model: PhotonicQCNN) -> dict:
    """Hardware-aware fields of one photonic QCNN (LOG.md, Phase 4 reporting)."""
    return {
        **model.resources(),
        "computation_space": "UNBUNCHED",
        "detector": "threshold",
        "input_state": "two-photon one-hot amplitude encoding (X and Y registers)",
        "postselection": "two clicks in distinct dense-stage modes, then the first num_classes outcomes",
        "backend": "MerLin SLOS (analytic) plus density-matrix conv/pool layers; simulator",
        "shots": "analytic (none)",
    }


def run_photonic_stride_candidate(
    cfg: dict, candidate: dict, status: dict, run_dir: Path, on_epoch=None
) -> dict:
    """Train and evaluate one photonic QCNN on the Table III task (Phase 4, P1).

    Same data, splits, seeds, optimiser, learning-rate grid, epochs and
    selection rule as the Table III runs; the candidate's ``stride`` is
    ``[conv_stride, pool_size]`` (photonic pooling stride equals its window).
    """
    device = torch.device(cfg["device"])
    pair, seed = candidate["pair"], candidate["seed"]
    conv_stride, pool_size = candidate["stride"]
    image_side = _require(cfg, "dataset.image_size")
    kernel_size = _require(cfg, "model.kernel_size")
    epochs = _require(cfg, "training.epochs")
    batch_size = _require(cfg, "training.batch_size")
    learning_rates = _learning_rates(cfg)
    eval_splits = _require(cfg, "evaluation.splits")
    splits = ["train", "val", *eval_splits]
    status["dataset"] = _dataset_status(cfg, splits)

    data = _load_pair(cfg, pair, seed, device, splits)
    logger.info(
        "DATASET_READY | pair=%s | seed=%d | %s",
        _pair_key(pair),
        seed,
        " | ".join(f"{s}={data[s][0].shape[0]}" for s in splits),
    )
    stride_key = _stride_key(candidate["stride"])
    tag = f"model=photonic_qcnn | pair={_pair_key(pair)} | stride={stride_key} | seed={seed}"

    def build():
        return PhotonicQCNN(image_side, kernel_size, conv_stride, pool_size, 2).to(
            device
        )

    logger.info(
        "TRAINING_STARTED | %s | epochs=%d | optimizer=adam | lrs=%s",
        tag,
        epochs,
        learning_rates,
    )
    best, lr_candidates = train_with_lr_selection(
        build,
        data["train"],
        data["val"],
        learning_rates,
        epochs,
        batch_size,
        seed,
        tag,
        on_epoch,
    )
    records: list[dict] = []
    for split in eval_splits:
        logger.info("EVALUATION_STARTED | %s | split=%s", tag, split)
        loss, accuracy = evaluate(best.model, *data[split])
        _log_evaluation(
            records,
            pair=_pair_key(pair),
            stride=stride_key,
            seed=seed,
            model="photonic_qcnn",
            split=split,
            accuracy=accuracy,
            loss=loss,
            mean_acceptance=best.model.last_acceptance,
            parameters=count_parameters(best.model),
            selected_lr=best.learning_rate,
        )
    return {
        "experiment": "photonic_stride_accuracy",
        "candidate": candidate,
        "selected_lr": best.learning_rate,
        "lr_candidates": lr_candidates,
        "hardware": _photonic_hardware_record(best.model),
        "records": records,
    }


def _noise_seed(kind: str, pair, sigma: float, seed: int) -> int:
    # Shared across model sizes for one (pair, sigma, seed): every size sees the
    # same noise stream, so the size comparison is paired. crc32 is stable
    # across processes, unlike Python's salted hash().
    return zlib.crc32(f"{kind}|{_pair_key(pair)}|{sigma:g}|{seed}".encode())


def run_noise_scaling_candidate(
    cfg: dict, candidate: dict, status: dict, run_dir: Path, on_epoch=None
) -> dict:
    """Train one model of the size ladder under fresh pixel noise (Phase 4, P2).

    Images are loaded on the [0, 1] pixel scale; ``GaussianPixelNoise`` adds a
    new noise draw at every forward pass (training, validation, test) and then
    Frobenius-normalises. The test noise stream is reseeded to a value shared
    by all sizes for the same (pair, sigma, seed).
    """
    dtype = cfg["dtype"].torch
    device = torch.device(cfg["device"])
    pair, seed, sigma = candidate["pair"], candidate["seed"], candidate["sigma"]
    model_name = candidate["model"]
    image_side = _require(cfg, "dataset.image_size")
    epochs = _require(cfg, "training.epochs")
    batch_size = _require(cfg, "training.batch_size")
    learning_rates = _learning_rates(cfg)
    splits = ["train", "val", "test"]
    status["dataset"] = _dataset_status(cfg, splits)
    status["dataset"]["noise"] = (
        f"fresh N(0, sigma^2) per pixel per forward pass on the [0, 1] scale, "
        f"before Frobenius normalisation; sigma={sigma:g}"
    )

    data = _load_pair(cfg, pair, seed, device, splits, normalize=False)
    data = {split: (x.to(dtype), y) for split, (x, y) in data.items()}
    logger.info(
        "DATASET_READY | pair=%s | seed=%d | sigma=%g | train=%d | val=%d | test=%d",
        _pair_key(pair),
        seed,
        sigma,
        *(data[s][0].shape[0] for s in splits),
    )

    if model_name == "photonic_qcnn":
        kernel, pool = candidate["kernel"], candidate["pool"]
        stride = _require(cfg, "model.conv_stride")

        def core():
            return PhotonicQCNN(image_side, kernel, stride, pool, 2)

        size_label = f"k={kernel} | p={pool}"
    elif model_name == "cnn":
        kernel, channels = candidate["kernel"], candidate["channels"]
        activation = _require(cfg, "model.activation")

        def core():
            return ChannelConvPoolNet(image_side, kernel, channels, 2, activation).to(
                dtype
            )

        size_label = f"k={kernel} | c={channels}"
    elif model_name == "logistic":

        def core():
            return LogisticRegression(image_side, 2).to(dtype)

        size_label = "logistic"
    else:
        raise ValueError(f"Unknown noise_size_scaling model {model_name!r}")

    train_noise_seed = _noise_seed("train", pair, sigma, seed)

    def build():
        return GaussianPixelNoise(core(), sigma, train_noise_seed).to(device)

    tag = (
        f"model={model_name} | {size_label} | pair={_pair_key(pair)} | "
        f"sigma={sigma:g} | seed={seed}"
    )
    logger.info(
        "TRAINING_STARTED | %s | epochs=%d | optimizer=adam | lrs=%s",
        tag,
        epochs,
        learning_rates,
    )
    best, lr_candidates = train_with_lr_selection(
        build,
        data["train"],
        data["val"],
        learning_rates,
        epochs,
        batch_size,
        seed,
        tag,
        on_epoch,
    )
    logger.info("EVALUATION_STARTED | %s | split=test", tag)
    best.model.reseed(_noise_seed("test", pair, sigma, seed))
    test_loss, test_accuracy = evaluate(best.model, *data["test"])
    record = {
        "pair": _pair_key(pair),
        "model": model_name,
        "size": size_label.replace(" | ", ","),
        "kernel": candidate.get("kernel", "n/a"),
        "pool": candidate.get("pool", "n/a"),
        "channels": candidate.get("channels", "n/a"),
        "sigma": sigma,
        "seed": seed,
        "split": "test",
        "parameters": count_parameters(best.model),
        "selected_lr": best.learning_rate,
        "final_val_accuracy": best.val_accuracy[-1],
        "test_loss": test_loss,
        "test_accuracy": test_accuracy,
    }
    hardware = None
    if model_name == "photonic_qcnn":
        record["mean_acceptance"] = best.model.model.last_acceptance
        hardware = _photonic_hardware_record(best.model.model)
    records: list[dict] = []
    _log_evaluation(records, **record)
    return {
        "experiment": "noise_size_scaling",
        "candidate": candidate,
        "selected_lr": best.learning_rate,
        "lr_candidates": lr_candidates,
        "hardware": hardware,
        "records": records,
    }


def _write_csv(path: Path, header: list[str], rows: list[list]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


def aggregate_sweep(cfg: dict, candidate_metrics: list[dict], sweep_dir: Path) -> dict:
    """Combine candidate metrics into the sweep summary (mean and std over seeds).

    For Fig. 6 the per-candidate loss curves are also concatenated into
    ``<sweep_dir>/losses.csv``.
    """
    experiment = cfg["experiment"]
    records = [record for metrics in candidate_metrics for record in metrics["records"]]
    lr_selection = [
        {
            "run_id": candidate_run_id(metrics["candidate"]),
            "selected_lr": metrics["selected_lr"],
            "candidates": metrics["lr_candidates"],
        }
        for metrics in candidate_metrics
    ]
    summary = {
        "experiment": experiment,
        "variant": cfg.get("variant"),
        "selection_rule": "max final-epoch validation accuracy over lr_grid; final-epoch weights",
        "records": records,
        "lr_selection": lr_selection,
    }
    if experiment == "table3_stride_accuracy":
        summary["paper_table3_percent"] = PAPER_TABLE3
        summary["summary"] = _summarize(
            records,
            ("pair", "stride", "model", "split", "qae_bits", "shots"),
            "accuracy",
        )
    elif experiment == "photonic_stride_accuracy":
        summary["paper_table3_percent"] = PAPER_TABLE3
        summary["hardware"] = [m["hardware"] for m in candidate_metrics[:1]]
        summary["summary"] = _summarize(
            records, ("pair", "stride", "model", "split"), "accuracy"
        ) + _summarize(records, ("pair", "stride", "model", "split"), "mean_acceptance")
    elif experiment == "noise_size_scaling":
        summary["shard"] = cfg.get("sweep", {}).get("shard")
        keys = ("pair", "model", "size", "parameters", "sigma")
        summary["summary"] = _summarize(records, keys, "test_accuracy")
    else:
        loss_rows = [
            row for metrics in candidate_metrics for row in metrics["loss_rows"]
        ]
        _write_csv(sweep_dir / "losses.csv", _LOSS_COLUMNS, loss_rows)
        summary["losses_path"] = "losses.csv"
        keys = ("pair", "model", "activation")
        summary["summary"] = (
            _summarize(records, keys, "test_accuracy")
            + _summarize(records, keys, "train_val_gap")
            + _summarize(records, keys, "final_val_loss")
        )
    return summary


def run_circuit_correctness(cfg: dict, status: dict, run_dir: Path) -> dict:
    """Compare gate-level Qiskit circuits with the analytic QCNNFS model."""
    check = _require(cfg, "circuit_check")
    pair = _require(cfg, "dataset.pairs")[0]
    seed = cfg["seed"]
    tolerance = check["tolerance"]
    kernel_size = _require(cfg, "model.kernel_size")
    pool_size = _require(cfg, "model.pool_size")
    status["dataset"] = _dataset_status(cfg, ["test_subset"])
    status["candidate"] = {"pair": pair, "num_images": check["num_images"]}

    images, _ = load_split(_pair_cfg(cfg, pair), "test_subset", seed)
    images = images[: check["num_images"]].cpu()
    logger.info("DATASET_READY | pair=%s | images=%d", _pair_key(pair), images.shape[0])
    rng = np.random.default_rng(seed)
    kernel = torch.as_tensor(rng.normal(size=(kernel_size, kernel_size)))
    results = []

    def add(name, error, **extra):
        passed = bool(error <= tolerance)
        results.append(
            {"check": name, "max_abs_error": float(error), "passed": passed, **extra}
        )
        logger.info(
            "EVALUATION_COMPLETED | check=%s | max_abs_error=%.3e | passed=%s%s",
            name,
            error,
            passed,
            "".join(f" | {k}={v}" for k, v in extra.items()),
        )

    for index, image in enumerate(images):
        image_np = image[0].double().numpy()
        for stride in check["conv_strides"]:
            logger.info(
                "EVALUATION_STARTED | check=conv | image=%d | stride=%d", index, stride
            )
            conv = circuits.build_conv_circuit(image_np, kernel.numpy(), stride)
            state = circuits.simulate_statevector(conv.circuit)
            exact = conv_good_probability(
                conv_features(image[None], kernel, stride)[0], kernel_size
            )
            error = np.abs(
                circuits.conv_good_probabilities(conv, state) - exact.numpy()
            ).max()
            add(
                "conv_good_probability",
                error,
                image=index,
                stride=stride,
                qubits=conv.circuit.num_qubits,
                index_violations=circuits.conv_index_violations(conv, state, stride),
            )

            if index == 0:
                qae_bits = check["qae_bits"]
                logger.info(
                    "EVALUATION_STARTED | check=conv_qae | stride=%d | t=%d",
                    stride,
                    qae_bits,
                )
                qae_circuit, evaluation = circuits.build_conv_qae_circuit(
                    conv, qae_bits
                )
                qae_state = circuits.simulate_statevector(qae_circuit)
                simulated = circuits.conv_qae_distribution(
                    qae_circuit, conv, evaluation, qae_state
                )
                analytic = (
                    qae_outcome_distribution(exact, qae_bits).numpy()
                    / conv.conv_side**2
                )
                total_variation = 0.5 * np.abs(simulated - analytic).sum()
                add(
                    "conv_qae_distribution_tv",
                    total_variation,
                    image=index,
                    stride=stride,
                    qae_bits=qae_bits,
                    qubits=qae_circuit.num_qubits,
                )

            features = conv_features(image[None], kernel, stride)[0]
            for pool_stride in check["pool_strides"]:
                logger.info(
                    "EVALUATION_STARTED | check=pool | image=%d | stride=%d-%d",
                    index,
                    stride,
                    pool_stride,
                )
                pool = circuits.build_pool_circuit(
                    features.numpy(), pool_size, pool_stride, check["feature_bits"]
                )
                state = circuits.simulate_statevector(pool.circuit)
                quantized = torch.as_tensor(pool.quantized_features)
                exact_pool = pool_good_probability(
                    window_sums(quantized[None], pool_size, pool_stride)[0],
                    pool_size,
                    features.shape[0],
                )
                error = np.abs(
                    circuits.pool_good_probabilities(pool, state) - exact_pool.numpy()
                ).max()
                add(
                    "pool_good_probability",
                    error,
                    image=index,
                    stride=f"{stride}-{pool_stride}",
                    qubits=pool.circuit.num_qubits,
                )

                averages = (
                    window_sums(features[None], pool_size, pool_stride)[0]
                    / pool_size**2
                )
                fc_weight = torch.as_tensor(
                    rng.uniform(-1, 1, size=(2, averages.numel()))
                )
                logger.info(
                    "EVALUATION_STARTED | check=fc | image=%d | stride=%d-%d",
                    index,
                    stride,
                    pool_stride,
                )
                fc = circuits.build_fc_circuit(
                    averages.numpy(),
                    fc_amplitude_weights(fc_weight).numpy(),
                    check["feature_bits"],
                )
                state = circuits.simulate_statevector(fc.circuit)
                exact_fc = fc_probabilities(
                    torch.as_tensor(fc.quantized_features).reshape(1, -1),
                    fc_amplitude_weights(fc_weight),
                )[0]
                error = np.abs(
                    circuits.fc_class_probabilities(fc, state) - exact_fc.numpy()
                ).max()
                add(
                    "fc_probabilities",
                    error,
                    image=index,
                    stride=f"{stride}-{pool_stride}",
                    qubits=fc.circuit.num_qubits,
                )

    # Fig. 2 QRAM-style loader with L-bit angles on one image.
    angle_bits = check["qram_angle_bits"]
    image_np = images[0, 0].double().numpy()
    stride = check["conv_strides"][0]
    logger.info(
        "EVALUATION_STARTED | check=conv_qram | L=%d | stride=%d", angle_bits, stride
    )
    conv = circuits.build_conv_circuit(
        image_np, kernel.numpy(), stride, "qram", angle_bits
    )
    state = circuits.simulate_statevector(conv.circuit)
    simulated = circuits.conv_good_probabilities(conv, state)

    def quantized_amplitude(values: np.ndarray) -> np.ndarray:
        thetas = np.arccos(np.clip(values, -1, 1))
        return np.cos(
            np.vectorize(lambda t: circuits.quantize_angle(t, angle_bits))(thetas)
        )

    q_image = torch.as_tensor(quantized_amplitude(image_np))
    q_kernel = torch.as_tensor(quantized_amplitude((kernel / kernel.norm()).numpy()))
    q_features = torch.nn.functional.conv2d(
        q_image[None, None], q_kernel[None, None], stride=stride
    )[0, 0]
    expected = conv_good_probability(q_features, kernel_size).numpy()
    exact = conv_good_probability(
        conv_features(images[:1], kernel, stride)[0], kernel_size
    ).numpy()
    add(
        "conv_qram_good_probability",
        np.abs(simulated - expected).max(),
        image=0,
        stride=stride,
        angle_bits=angle_bits,
        qubits=conv.circuit.num_qubits,
        deviation_from_exact_angles=float(np.abs(simulated - exact).max()),
    )

    return {
        "experiment": "circuit_correctness",
        "tolerance": tolerance,
        "all_passed": all(r["passed"] for r in results),
        "checks": results,
    }


def run_resource_audit(cfg: dict, status: dict, run_dir: Path) -> dict:
    """Qubit counts of the built circuits against the paper's formulas."""
    audit = _require(cfg, "resource_audit")
    status["dataset"] = {
        "name": "none",
        "splits": [],
        "preprocessing": "none",
        "subset": "random data; qubit counts are data-independent",
    }
    status["candidate"] = audit
    logger.info("DATASET_READY | no dataset (circuit construction only)")
    rows = []
    for image_side in audit["image_sides"]:
        precision = max(
            1, int(np.ceil(np.log2(image_side)))
        )  # paper: L = log 1/eps = ceil(log M)
        for kernel_size in audit["kernel_sizes"]:
            for stride in audit["strides"]:
                for pool_stride in audit["pool_strides"]:
                    if kernel_size > image_side:
                        continue
                    conv_side = (image_side - kernel_size) // stride + 1
                    if audit["pool_size"] > conv_side:
                        continue
                    logger.info(
                        "EVALUATION_STARTED | M=%d | N=%d | s=%d | s'=%d",
                        image_side,
                        kernel_size,
                        stride,
                        pool_stride,
                    )
                    row = audit_row(
                        image_side,
                        kernel_size,
                        stride,
                        audit["pool_size"],
                        pool_stride,
                        precision,
                        precision,
                        audit["feature_bits"],
                    )
                    rows.append(row)
                    logger.info(
                        "EVALUATION_COMPLETED | M=%d | N=%d | s=%d | s'=%d | conv_qubits=%d | "
                        "pool_qubits=%d | paper_working_full=%d | paper_working_reduced=%d",
                        image_side,
                        kernel_size,
                        stride,
                        pool_stride,
                        row["conv_registers"]["total"],
                        row["pool_registers"]["total"],
                        row["paper_working_memory"]["full"],
                        row["paper_working_memory"]["reduced"],
                    )
    return {"experiment": "resource_audit", "rows": rows}


_SINGLE_RUNNERS = {
    "circuit_correctness": run_circuit_correctness,
    "resource_audit": run_resource_audit,
}
_CANDIDATE_RUNNERS = {
    "table3_stride_accuracy": run_table3_candidate,
    "fig6_cpnn_vs_ccnn": run_fig6_candidate,
    "photonic_stride_accuracy": run_photonic_stride_candidate,
    "noise_size_scaling": run_noise_scaling_candidate,
}


def _json_ready(value):
    if isinstance(value, dict):
        return {str(k): _json_ready(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(v) for v in value]
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    return value


# Model-selection record for run_status.json. The logging contract requires a
# direction of minimize or maximize even for experiments that select nothing;
# those name the quantity their pass/fail check is judged on.
_SELECTION = {
    "table3_stride_accuracy": {
        "name": "val_accuracy_over_lr_grid",
        "direction": "maximize",
        "split": "val",
        "checkpoint": "final_epoch",
    },
    "fig6_cpnn_vs_ccnn": {
        "name": "val_accuracy_over_lr_grid",
        "direction": "maximize",
        "split": "val",
        "checkpoint": "final_epoch",
    },
    "photonic_stride_accuracy": {
        "name": "val_accuracy_over_lr_grid",
        "direction": "maximize",
        "split": "val",
        "checkpoint": "final_epoch",
    },
    "noise_size_scaling": {
        "name": "val_accuracy_over_lr_grid",
        "direction": "maximize",
        "split": "val",
        "checkpoint": "final_epoch",
    },
    "circuit_correctness": {
        "name": "max_abs_error_vs_analytic (no model selection)",
        "direction": "minimize",
        "split": "none",
        "checkpoint": "none",
    },
    "resource_audit": {
        "name": "built_minus_paper_qubits (no model selection)",
        "direction": "minimize",
        "split": "none",
        "checkpoint": "none",
    },
}
# Sweep-status rewrite cadence while a candidate trains.
_PROGRESS_EVERY_EPOCHS = 10
_LOG_FORMAT = "%(asctime)sZ [%(levelname)s] %(message)s"
_LOG_DATEFMT = "%Y-%m-%dT%H:%M:%S"


def _log_level(cfg: dict) -> int:
    return getattr(logging, str(cfg.get("logging", {}).get("level", "info")).upper())


def _execute_run(
    cfg: dict,
    run_dir: Path,
    body,
    *,
    sweep_id: str | None = None,
    candidate: dict | None = None,
) -> dict:
    """Run ``body(status)`` as one logged run and write its status and metrics.

    ``run_dir`` must already hold ``config_snapshot.json``. Writes
    ``run.log``, ``run_status.json`` and ``metrics.json`` there; on an
    exception the status is ``FAILED`` with the error and the exception is
    re-raised.
    """
    configure_logging(run_dir / "run.log", level=_log_level(cfg))
    experiment = cfg["experiment"]
    status_path = run_dir / "run_status.json"
    config_path = run_dir / "config_snapshot.json"
    seed = candidate["seed"] if candidate else cfg["seed"]
    status = {
        "schema_version": STATUS_SCHEMA_VERSION,
        "run_id": run_dir.name,
        "sweep_id": sweep_id,
        "candidate": candidate,
        "seed": seed,
        "repetition": None,
        "status": "RUNNING",
        "started_at": utc_now(),
        "completed_at": None,
        "code": git_state(REPO_ROOT),
        "dataset": None,
        "selection": _SELECTION[experiment],
        "log_path": "run.log",
        "config_path": config_path.name,
        "config_sha256": sha256(config_path),
        "metrics_path": None,
        "metrics_sha256": None,
        "error": None,
    }
    write_json(status_path, _json_ready(status))
    logger.info(
        "RUN_STARTED | run_id=%s | experiment=%s | variant=%s | seed=%s",
        run_dir.name,
        experiment,
        cfg.get("variant"),
        seed,
    )
    try:
        metrics = _json_ready(body(status))
        metrics_path = run_dir / "metrics.json"
        write_json(metrics_path, metrics)
        logger.info("METRICS_WRITTEN | path=%s", metrics_path.name)
        status.update(
            status="COMPLETED",
            completed_at=utc_now(),
            metrics_path=metrics_path.name,
            metrics_sha256=sha256(metrics_path),
        )
        write_json(status_path, _json_ready(status))
        logger.info("RUN_COMPLETED | run_id=%s", run_dir.name)
        return metrics
    except Exception as exc:
        status.update(
            status="FAILED",
            completed_at=utc_now(),
            error={"type": type(exc).__name__, "message": str(exc)},
        )
        write_json(status_path, _json_ready(status))
        logger.exception("RUN_FAILED | run_id=%s", run_dir.name)
        raise


def _sweep_logger(sweep_dir: Path, level: int) -> logging.Logger:
    """Logger writing only to ``sweep.log`` and stderr, independent of run logs."""
    sweep_logger = logging.getLogger(f"{__name__}.sweep")
    for handler in list(sweep_logger.handlers):
        handler.close()
        sweep_logger.removeHandler(handler)
    formatter = logging.Formatter(_LOG_FORMAT, datefmt=_LOG_DATEFMT)
    for handler in (
        logging.FileHandler(sweep_dir / "sweep.log", encoding="utf-8"),
        logging.StreamHandler(sys.stderr),
    ):
        handler.setFormatter(formatter)
        sweep_logger.addHandler(handler)
    sweep_logger.setLevel(level)
    sweep_logger.propagate = False
    return sweep_logger


def run_sweep(cfg: dict, sweep_dir: Path) -> dict:
    """Coordinate a Table III or Fig. 6 sweep inside the runtime's run directory.

    Writes ``sweep.log``, ``sweep_status.json`` and ``summary.json`` to
    ``sweep_dir`` and one run directory per candidate under
    ``sweep_dir/candidates/``. Stops at the first failed candidate, records
    the sweep as ``FAILED`` and re-raises.
    """
    sweep_id = sweep_dir.name
    snapshot = json.loads(
        (sweep_dir / "config_snapshot.json").read_text(encoding="utf-8")
    )
    planned = expand_candidates(cfg)
    shard = cfg.get("sweep", {}).get("shard")
    candidates = shard_candidates(planned, shard)
    runner = _CANDIDATE_RUNNERS[cfg["experiment"]]
    sweep_log = _sweep_logger(sweep_dir, _log_level(cfg))
    status_path = sweep_dir / "sweep_status.json"
    status = {
        "schema_version": STATUS_SCHEMA_VERSION,
        "sweep_id": sweep_id,
        "status": "RUNNING",
        "started_at": utc_now(),
        "completed_at": None,
        "code": git_state(REPO_ROOT),
        "expected_runs": len(candidates),
        # A shard runs a fixed slice of the full planned candidate list.
        "shard": shard,
        "planned_runs_all_shards": len(planned),
        "runs": [],
        "summary_path": None,
        # Learning-rate selection happens inside each run; the sweep itself
        # selects nothing.
        "selected_candidates": [],
        "error": None,
    }
    write_json(status_path, status)
    sweep_log.info(
        "SWEEP_STARTED | sweep_id=%s | experiment=%s | expected_runs=%d",
        sweep_id,
        cfg["experiment"],
        len(candidates),
    )
    candidate_metrics = []
    try:
        for candidate in candidates:
            run_id = candidate_run_id(candidate)
            run_dir = sweep_dir / "candidates" / run_id
            run_dir.mkdir(parents=True, exist_ok=False)
            run_snapshot = copy.deepcopy(snapshot)
            run_snapshot["dataset"]["pairs"] = [candidate["pair"]]
            run_snapshot["seeds"] = [candidate["seed"]]
            run_snapshot["seed"] = candidate["seed"]
            run_snapshot["candidate"] = candidate
            write_json(run_dir / "config_snapshot.json", run_snapshot)
            relative = f"candidates/{run_id}"
            entry = {
                "run_id": run_id,
                "candidate": candidate,
                "seed": candidate["seed"],
                "repetition": None,
                "status": "RUNNING",
                "run_dir": relative,
                "run_log": f"{relative}/run.log",
                "run_status": f"{relative}/run_status.json",
                "config_path": f"{relative}/config_snapshot.json",
                "metrics_path": f"{relative}/metrics.json",
            }
            # Natural progress unit: training epochs over every learning rate.
            total_epochs = _require(cfg, "training.epochs") * len(_learning_rates(cfg))
            entry["progress"] = {"current": 0, "total": total_epochs, "unit": "epoch"}
            status["runs"].append(entry)
            write_json(status_path, status)

            def on_epoch(entry=entry, total_epochs=total_epochs):
                entry["progress"]["current"] += 1
                current = entry["progress"]["current"]
                if current % _PROGRESS_EVERY_EPOCHS == 0 or current == total_epochs:
                    write_json(status_path, status)
                    sweep_log.info("SWEEP_PROGRESS | %s", sweep_progress(status))

            sweep_log.info(
                "CANDIDATE_STARTED | run_id=%s | candidate=%s", run_id, candidate
            )
            sweep_log.info("SWEEP_PROGRESS | %s", sweep_progress(status))
            try:
                metrics = _execute_run(
                    cfg,
                    run_dir,
                    lambda run_status, candidate=candidate, run_dir=run_dir, on_epoch=on_epoch: (
                        runner(cfg, candidate, run_status, run_dir, on_epoch)
                    ),
                    sweep_id=sweep_id,
                    candidate=candidate,
                )
            except Exception:
                entry["status"] = "FAILED"
                write_json(status_path, status)
                sweep_log.info("CANDIDATE_FAILED | run_id=%s", run_id)
                raise
            entry["status"] = "COMPLETED"
            write_json(status_path, status)
            candidate_metrics.append(metrics)
            sweep_log.info(
                "CANDIDATE_COMPLETED | run_id=%s | metrics=%s",
                run_id,
                entry["metrics_path"],
            )
            sweep_log.info("SWEEP_PROGRESS | %s", sweep_progress(status))

        summary = aggregate_sweep(cfg, candidate_metrics, sweep_dir)
        summary_path = sweep_dir / "summary.json"
        write_json(summary_path, _json_ready(summary))
        status.update(
            status="COMPLETED", completed_at=utc_now(), summary_path=summary_path.name
        )
        write_json(status_path, status)
        sweep_log.info(
            "SWEEP_COMPLETED | summary=%s | selected=%s", summary_path.name, []
        )
        return summary
    except Exception as exc:
        status.update(
            status="FAILED",
            completed_at=utc_now(),
            error={"type": type(exc).__name__, "message": str(exc)},
        )
        write_json(status_path, status)
        sweep_log.exception("SWEEP_FAILED | sweep_id=%s", sweep_id)
        raise
    finally:
        for handler in list(sweep_log.handlers):
            handler.close()
            sweep_log.removeHandler(handler)


def train_and_evaluate(cfg, run_dir: Path) -> None:
    """Run the experiment named by ``cfg["experiment"]`` and write its artifacts.

    ``circuit_correctness`` and ``resource_audit`` are single runs:
    ``run_dir`` receives ``run.log``, ``run_status.json`` and
    ``metrics.json``. ``table3_stride_accuracy`` and ``fig6_cpnn_vs_ccnn``
    are sweeps: ``run_dir`` receives ``sweep.log``, ``sweep_status.json``,
    ``summary.json`` (and ``losses.csv`` for Fig. 6), with one run directory
    per candidate under ``run_dir/candidates/``.

    Parameters
    ----------
    cfg : dict
        Resolved configuration (defaults, overlays and CLI flags applied).
    run_dir : pathlib.Path
        Timestamped output directory created by the shared runtime. It must
        contain the runtime's ``config_snapshot.json``.

    Raises
    ------
    ValueError
        If ``cfg["experiment"]`` is not one of ``EXPERIMENTS``.
    """
    run_dir = Path(run_dir)
    experiment = _require(cfg, "experiment")
    if experiment in _CANDIDATE_RUNNERS:
        run_sweep(cfg, run_dir)
    elif experiment in _SINGLE_RUNNERS:
        runner = _SINGLE_RUNNERS[experiment]
        _execute_run(cfg, run_dir, lambda status: runner(cfg, status, run_dir))
    else:
        raise ValueError(
            f"Unknown experiment {experiment!r}; expected one of {EXPERIMENTS}"
        )
