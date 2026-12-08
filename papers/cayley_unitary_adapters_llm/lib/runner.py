"""Runtime entry point: ``train_and_evaluate(cfg, run_dir)``.

Two experiment kinds (``experiment.kind``):

* ``train_adapter``: load a frozen backbone, insert adapters (Cayley BDU or a
  classical baseline/control), train them with KD + CE on the training mix,
  and evaluate with lm-eval (optionally before training and under QPU
  emulation).
* ``compress_backbone``: build the substitute compressed SmolLM2 (S0,
  truncated SVD to a parameter target) and evaluate it.

Artifacts (public reproduction contract, paths relative to ``run_dir``):

* ``run.log``, ``run_status.json``, ``config_snapshot.json`` - logging contract.
* ``metrics.json`` - parameter counts, data/training summaries and every
  benchmark result (``before_training``, ``after_training``,
  ``emulation/<variant>``).
* ``losses.csv`` - per-optimizer-step training losses (train_adapter).
* ``adapter_state.safetensors`` - adapter parameters and buffers
  (train_adapter, when ``outputs.save_adapter``).
* ``backbone/factors.safetensors`` and ``backbone/compression.json``
  (compress_backbone).
"""

from __future__ import annotations

import csv
import json
import logging
import math
import os
import shutil
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file, save_file
from torch import nn

from runtime_lib.dtypes import dtype_torch

from .adapters import AdaptedLinear, QpuEmulation, _BlockTransform
from .backbone import (
    build_teacher,
    insert_adapters,
    load_causal_lm,
    load_tokenizer,
    trainable_parameters,
)
from .compression import LowRankLinear, compress_projections_svd, save_compressed
from .config_access import require, require_choice
from .data import build_dataloader, build_token_cache, paper_data_dir
from .evaluation import evaluate_benchmarks
from .experiment_logging import (
    configure_logging,
    git_state,
    sha256,
    utc_now,
    write_json,
)
from .training import train_adapters

logger = logging.getLogger(__name__)

_PAPER_DIR = Path(__file__).resolve().parents[1]
_LOG_LEVELS = {
    "debug": logging.DEBUG,
    "info": logging.INFO,
    "warning": logging.WARNING,
    "error": logging.ERROR,
}
EXPERIMENT_KINDS = ("train_adapter", "compress_backbone", "heal_backbone")
TRAINABLE_ADAPTERS = (
    "cayley_bdu",
    "unconstrained_bdu",
    "lora",
    "diagonal_scale",
    "photonic_bdu",
)


def _json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    label = getattr(value, "label", None)
    return label if label is not None else str(value)


def _initial_status(cfg: dict, run_dir: Path, config_path: Path) -> dict:
    eval_cfg = require(cfg, "evaluation")
    return {
        "schema_version": 1,
        "run_id": run_dir.name,
        "sweep_id": os.environ.get("ALPS_SWEEP_ID"),
        # Inside a sweep, utils/run_sweep.py passes the candidate name and
        # repetition so the run status matches its sweep_status.json entry.
        "candidate": os.environ.get("ALPS_SWEEP_CANDIDATE")
        or {
            "experiment": require(cfg, "experiment.id"),
            "kind": require(cfg, "experiment.kind"),
            "adapter": cfg.get("adapter", {}).get("type"),
            "lr": cfg.get("training", {}).get("lr"),
        },
        "seed": require(cfg, "seed"),
        "repetition": (
            int(os.environ["ALPS_SWEEP_REPETITION"])
            if "ALPS_SWEEP_REPETITION" in os.environ
            else None
        ),
        "status": "RUNNING",
        "started_at": utc_now(),
        "completed_at": None,
        "code": git_state(_PAPER_DIR),
        "dataset": {
            "name": "training mix (10 HF sources) + lm-eval benchmarks (local parquet)",
            "splits": [
                "train: packed training-mix sequences",
                "heldout_mix: first data.validation_sequences packed sequences",
                f"benchmarks: wikitext {require(eval_cfg, 'wikitext_split')} and others",
            ],
            "preprocessing": "backbone tokenizer, EOS-separated documents, packed to data.seq_len",
            "subset": "reduced-scope mix (data.total_tokens), see LOG.md Data Acquisition Log",
        },
        "selection": {
            "name": "wikitext word_perplexity",
            "direction": "minimize",
            "split": f"wikitext {require(eval_cfg, 'wikitext_split')}",
            "checkpoint": "final",
        },
        "log_path": "run.log",
        "config_path": "config_snapshot.json",
        "config_sha256": sha256(config_path),
        "metrics_path": None,
        "metrics_sha256": None,
        "error": None,
    }


def _log_benchmarks(label: str, results: dict[str, dict[str, float]]) -> None:
    for task, metrics in results.items():
        shown = " | ".join(f"{k}={v:.6g}" for k, v in sorted(metrics.items()))
        logger.info(
            "EVALUATION_COMPLETED | phase=%s | task=%s | %s", label, task, shown
        )


def _run_benchmarks(
    label: str, model: nn.Module, tokenizer, paper_dir: Path, eval_cfg: dict
) -> dict:
    logger.info(
        "EVALUATION_STARTED | phase=%s | tasks=%s | limit=%s",
        label,
        ",".join(require(eval_cfg, "tasks")),
        require(eval_cfg, "limit"),
    )
    model.eval()
    with torch.no_grad():
        results = evaluate_benchmarks(model, tokenizer, paper_dir, eval_cfg)
    _log_benchmarks(label, results)
    return results


def _set_emulation(model: nn.Module, emulation: QpuEmulation | None, seed: int) -> int:
    transforms = [
        m.input_transform
        for m in model.modules()
        if isinstance(m, AdaptedLinear)
        and isinstance(m.input_transform, _BlockTransform)
    ]
    for index, transform in enumerate(transforms):
        transform.emulation = emulation
        if emulation is None:
            transform.emulation_generator = None
        else:
            device = next(model.parameters()).device
            transform.emulation_generator = torch.Generator(device=device).manual_seed(
                seed + index
            )
    return len(transforms)


def _adapter_state(model: nn.Module) -> dict[str, torch.Tensor]:
    state = {}
    for name, module in model.named_modules():
        if not isinstance(module, AdaptedLinear):
            continue
        for part_name in ("input_transform", "output_update"):
            part = getattr(module, part_name)
            if part is None:
                continue
            for key, tensor in part.state_dict().items():
                state[f"{name}.{part_name}.{key}"] = tensor.detach().contiguous().cpu()
    return state


def _load_adapter_state(model: nn.Module, path: Path) -> int:
    """Load a saved ``adapter_state.safetensors`` into the inserted adapters.

    Every key written by :func:`_adapter_state` must match the current model
    exactly (same sites, adapter type and shapes); anything else fails.
    """
    saved = load_file(str(path))
    expected = _adapter_state(model)
    if set(saved) != set(expected):
        missing = sorted(set(expected) - set(saved))[:5]
        unexpected = sorted(set(saved) - set(expected))[:5]
        raise ValueError(
            f"adapter state {path} does not match the model: missing {missing}, "
            f"unexpected {unexpected}"
        )
    for name, module in model.named_modules():
        if not isinstance(module, AdaptedLinear):
            continue
        for part_name in ("input_transform", "output_update"):
            part = getattr(module, part_name)
            if part is None:
                continue
            prefix = f"{name}.{part_name}."
            part.load_state_dict(
                {
                    key[len(prefix) :]: tensor
                    for key, tensor in saved.items()
                    if key.startswith(prefix)
                },
                strict=True,
            )
    return len(saved)


def _write_losses(path: Path, history: list[dict]) -> None:
    fields = sorted({key for record in history for key in record})
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(history)


def _train_adapter_experiment(cfg: dict, run_dir: Path, metrics: dict) -> None:
    device = torch.device(require(cfg, "device"))
    param_dtype = dtype_torch(require(cfg, "dtype"))
    data_root = require(cfg, "data_root")
    paper_dir = paper_data_dir(cfg)
    backbone_cfg = require(cfg, "backbone")
    adapter_cfg = require(cfg, "adapter")
    eval_cfg = require(cfg, "evaluation")
    training_cfg = require(cfg, "training")

    tokenizer = load_tokenizer(data_root, backbone_cfg)
    tokenizer_name = str(require(backbone_cfg, "path"))
    student, compression_record = load_causal_lm(data_root, backbone_cfg, device)
    teacher = build_teacher(cfg, student, device)

    train_loader = build_dataloader(cfg, "train", tokenizer, tokenizer_name)
    validation_loader = build_dataloader(cfg, "validation", tokenizer, tokenizer_name)
    _, data_metadata = build_token_cache(cfg, tokenizer, tokenizer_name)
    logger.info(
        "DATASET_READY | cache=%s | packed_tokens=%d | seq_len=%d | train_batches=%d | "
        "heldout_sequences=%d",
        data_metadata["cache_key"],
        data_metadata["total_tokens_packed"],
        data_metadata["seq_len"],
        len(train_loader),
        len(validation_loader.dataset),
    )
    metrics["data"] = data_metadata

    adapter_type = require(adapter_cfg, "type")
    adapted = (
        insert_adapters(student, adapter_cfg, param_dtype)
        if adapter_type != "none"
        else {}
    )
    parameters = trainable_parameters(student)
    n_trainable = sum(p.numel() for p in parameters)
    if adapter_type in TRAINABLE_ADAPTERS and n_trainable == 0:
        raise RuntimeError(
            f"Adapter type {adapter_type!r} produced no trainable parameters"
        )
    metrics["parameters"] = {
        "backbone_total": int(
            sum(p.numel() for p in student.parameters() if not p.requires_grad)
        ),
        "adapter_trainable": int(n_trainable),
        "adapter_sites": list(adapted),
        "n_sites": len(adapted),
    }
    metrics["compression"] = compression_record
    logger.info(
        "Adapters inserted: type=%s | sites=%d | trainable_params=%d",
        adapter_type,
        len(adapted),
        n_trainable,
    )

    if require(eval_cfg, "before_training"):
        metrics["before_training"] = _run_benchmarks(
            "before_training", student, tokenizer, paper_dir, eval_cfg
        )

    load_state_path = require(adapter_cfg, "load_state_path")
    if load_state_path is not None:
        # Phase 5 re-scoring: evaluate a saved adapter, never train it.
        if int(require(training_cfg, "epochs")) != 0:
            raise ValueError("adapter.load_state_path requires training.epochs = 0")
        state_path = Path(load_state_path)
        n_tensors = _load_adapter_state(student, state_path)
        metrics["loaded_adapter_state"] = {
            "path": str(state_path),
            "sha256": sha256(state_path),
            "tensors": n_tensors,
        }
        logger.info(
            "ADAPTER_STATE_LOADED | path=%s | tensors=%d", state_path, n_tensors
        )

    if n_trainable > 0 and int(require(training_cfg, "epochs")) > 0:
        curve_every_steps = require(eval_cfg, "curve_every_steps")
        eval_every_steps = int(require(training_cfg, "eval_every_steps"))
        if curve_every_steps and int(curve_every_steps) % eval_every_steps != 0:
            raise ValueError(
                "evaluation.curve_every_steps must be a multiple of "
                f"training.eval_every_steps ({eval_every_steps}), got {curve_every_steps}"
            )
        learning_curve: list[dict] = []

        def record_learning_curve(step: int) -> bool:
            # Learning-curve check (LOG.md "S2 learning-curve plan"): WikiText-2
            # validation word PPL during training, never used to stop or select.
            if step % int(curve_every_steps) != 0:
                return False
            split_cfg = dict(eval_cfg, tasks=["wikitext"], wikitext_split="validation")
            result = _run_benchmarks(
                f"curve_step_{step}", student, tokenizer, paper_dir, split_cfg
            )
            student.train()
            ppl = float(result["wikitext_validation"]["word_perplexity"])
            learning_curve.append({"step": step, "wikitext_validation_word_ppl": ppl})
            logger.info(
                "CURVE_CHECKPOINT | step=%d | validation_word_ppl=%.4f", step, ppl
            )
            return False

        student.train()
        result = train_adapters(
            student,
            parameters,
            teacher,
            train_loader,
            validation_loader,
            cfg,
            device,
            int(tokenizer.eos_token_id),
            on_evaluation=record_learning_curve if curve_every_steps else None,
        )
        if curve_every_steps:
            metrics["learning_curve"] = learning_curve
        student.eval()
        _write_losses(run_dir / "losses.csv", result.history)
        logger.info("Wrote artifact losses.csv (%d steps)", len(result.history))
        metrics["training"] = {
            "optimizer_steps": result.optimizer_steps,
            "tokens_seen": result.tokens_seen,
            "wall_clock_seconds": result.wall_clock_seconds,
            "tokens_per_second": result.tokens_seen
            / max(result.wall_clock_seconds, 1e-9),
            "final_train_loss": result.history[-1]["loss"],
            "heldout": result.validation,
            "losses_path": "losses.csv",
        }
        logger.info(
            "TRAINING_COMPLETED | steps=%d | tokens=%d | wall_clock_s=%.1f | tokens_per_s=%.1f",
            result.optimizer_steps,
            result.tokens_seen,
            result.wall_clock_seconds,
            metrics["training"]["tokens_per_second"],
        )
    else:
        logger.info(
            "TRAINING_SKIPPED | adapter=%s | trainable_params=%d | epochs=%s",
            adapter_type,
            n_trainable,
            training_cfg.get("epochs"),
        )

    metrics["after_training"] = _run_benchmarks(
        "after_training", student, tokenizer, paper_dir, eval_cfg
    )

    variants = require(eval_cfg, "emulation_variants")
    if variants:
        metrics["emulation"] = {}
        for variant in variants:
            emulation = QpuEmulation(
                shots=int(variant["shots"]),
                depolarizing_lambda=float(variant["depolarizing_lambda"]),
                readout_error=float(variant["readout_error"]),
            )
            n_emulated = _set_emulation(student, emulation, int(variant["seed"]))
            if n_emulated == 0:
                raise ValueError("emulation_variants need block-diagonal adapters")
            try:
                label = f"emulation_{variant['name']}"
                metrics["emulation"][variant["name"]] = {
                    "settings": dict(variant),
                    "results": _run_benchmarks(
                        label, student, tokenizer, paper_dir, eval_cfg
                    ),
                }
            finally:
                _set_emulation(student, None, 0)

    photonic_variants = require(eval_cfg, "photonic_variants")
    if photonic_variants:
        # Phase 4 MerLin adaptation: interferometer noise and finite-shot photon
        # counting, evaluation only (LOG.md "Phase 4 Adaptation Plan").
        from .photonic_adapter_merlin import (
            PhotonicEvaluation,
            set_photonic_evaluation,
        )

        metrics["photonic_evaluation"] = {}
        for variant in photonic_variants:
            evaluation = PhotonicEvaluation(
                shots=int(variant["shots"]),
                phase_imprecision=float(variant["phase_imprecision"]),
            )
            n_photonic = set_photonic_evaluation(
                student, evaluation, int(variant["seed"])
            )
            if n_photonic == 0:
                raise ValueError("photonic_variants need photonic_bdu adapters")
            try:
                label = f"photonic_{variant['name']}"
                metrics["photonic_evaluation"][variant["name"]] = {
                    "settings": dict(variant),
                    "results": _run_benchmarks(
                        label, student, tokenizer, paper_dir, eval_cfg
                    ),
                }
            finally:
                set_photonic_evaluation(student, None, 0)

    if require(cfg, "outputs.save_adapter") and adapted:
        state = _adapter_state(student)
        save_file(state, str(run_dir / "adapter_state.safetensors"))
        metrics["adapter_state_path"] = "adapter_state.safetensors"
        logger.info("Wrote artifact adapter_state.safetensors (%d tensors)", len(state))


def _record_degradation(metrics: dict, compression_cfg: dict) -> None:
    """Store compressed / original WikiText word PPL and its distance to target.

    The substitute backbone is tuned to the paper's degradation ratio
    (35.31 / 24.10, LOG.md "S0 result"); ``target_ppl_ratio`` is optional so
    the parameter-matched S0 config keeps working without it.
    """
    try:
        original = metrics["original"]["wikitext_test"]["word_perplexity"]
        compressed = metrics["compressed"]["wikitext_test"]["word_perplexity"]
    except KeyError:
        return
    ratio = float(compressed) / float(original)
    degradation = {"wikitext_word_ppl_ratio": ratio}
    target = compression_cfg.get("target_ppl_ratio")
    if target is not None:
        degradation["target_ppl_ratio"] = float(target)
        degradation["abs_log_ratio_error"] = abs(math.log(ratio / float(target)))
    metrics["degradation"] = degradation
    logger.info("DEGRADATION | %s", degradation)


def _compress_backbone_experiment(cfg: dict, run_dir: Path, metrics: dict) -> None:
    device = torch.device(require(cfg, "device"))
    data_root = require(cfg, "data_root")
    paper_dir = paper_data_dir(cfg)
    backbone_cfg = require(cfg, "backbone")
    compression_cfg = require(cfg, "compression")
    eval_cfg = require(cfg, "evaluation")
    if require(backbone_cfg, "source") != "hf":
        raise ValueError(
            "compress_backbone starts from the original HF backbone (source='hf')"
        )

    tokenizer = load_tokenizer(data_root, backbone_cfg)
    model, _ = load_causal_lm(data_root, backbone_cfg, device)
    logger.info(
        "DATASET_READY | evaluation data=%s | tasks=%s",
        paper_dir,
        ",".join(require(eval_cfg, "tasks")),
    )
    if require(eval_cfg, "before_training"):
        metrics["original"] = _run_benchmarks(
            "original", model, tokenizer, paper_dir, eval_cfg
        )
    target_total_params = compression_cfg.get("target_total_params")
    rank_fraction = compression_cfg.get("rank_fraction")
    record = compress_projections_svd(
        model,
        require(compression_cfg, "rank_allocation"),
        target_total_params=None
        if target_total_params is None
        else int(target_total_params),
        rank_fraction=None if rank_fraction is None else float(rank_fraction),
    )
    metrics["compression"] = record
    metrics["compressed"] = _run_benchmarks(
        "compressed", model, tokenizer, paper_dir, eval_cfg
    )
    _record_degradation(metrics, compression_cfg)
    written = save_compressed(model, record, run_dir / "backbone")
    metrics["backbone_files"] = [str(path.relative_to(run_dir)) for path in written]
    logger.info("Wrote artifacts %s", ", ".join(metrics["backbone_files"]))
    export_dirname = require(compression_cfg, "export_dirname")
    if export_dirname:
        export_dir = paper_dir / export_dirname
        export_dir.mkdir(parents=True, exist_ok=True)
        for path in written:
            shutil.copy2(path, export_dir / path.name)
        metrics["exported_to"] = str(export_dir)
        logger.info("Exported compressed backbone to %s", export_dir)


def _wikitext_splits(
    label: str, model: nn.Module, tokenizer, paper_dir: Path, eval_cfg: dict
) -> dict:
    """WikiText-2 word PPL on validation (stopping rule) and test (reporting)."""
    results = {}
    for split in ("validation", "test"):
        split_cfg = dict(eval_cfg, tasks=["wikitext"], wikitext_split=split)
        results.update(
            _run_benchmarks(f"{label}_{split}", model, tokenizer, paper_dir, split_cfg)
        )
    return results


def _heal_backbone_experiment(cfg: dict, run_dir: Path, metrics: dict) -> None:
    """S0c: compress to the paper's size, then heal the factors by distillation.

    The healed substitute must match both CompactifAI targets: 94.8M total
    parameters and the paper's WikiText degradation (35.31 / 24.10). All
    low-rank factors are trained against the frozen original model (teacher)
    on the training mix; embeddings and norms stay frozen. Pre-registered
    stopping rule (LOG.md "S0c plan"): at every held-out evaluation the
    WikiText-2 *validation* word PPL is measured, and healing stops at the
    first evaluation whose ratio to the original's validation PPL is
    <= ``healing.target_ppl_ratio``. The factors at that step are saved and
    exported; the test split is only reported.

    ``healing.export_when_target_missed`` decides what happens when the full
    budget ends above the target: True exports the factors at the end of the
    budget anyway (user decision 2026-11-27, LOG.md "S0c result"), False
    keeps them only in the run directory. Every
    ``healing.checkpoint_every_steps`` optimizer steps (checked at the
    held-out evaluations) the current factors are written to
    ``backbone_checkpoint/`` so a run cut off by a time limit keeps its
    latest healed factors. The checkpoint holds weights only; training is not
    resumable from it.
    """
    device = torch.device(require(cfg, "device"))
    data_root = require(cfg, "data_root")
    paper_dir = paper_data_dir(cfg)
    backbone_cfg = require(cfg, "backbone")
    compression_cfg = require(cfg, "compression")
    healing_cfg = require(cfg, "healing")
    eval_cfg = require(cfg, "evaluation")
    if require(backbone_cfg, "source") != "hf":
        raise ValueError("heal_backbone starts from the original HF backbone")
    target_ratio = float(require(healing_cfg, "target_ppl_ratio"))
    export_when_target_missed = bool(require(healing_cfg, "export_when_target_missed"))
    checkpoint_every_steps = int(require(healing_cfg, "checkpoint_every_steps"))
    if checkpoint_every_steps < 1:
        raise ValueError("healing.checkpoint_every_steps must be >= 1")

    tokenizer = load_tokenizer(data_root, backbone_cfg)
    tokenizer_name = str(require(backbone_cfg, "path"))
    student, _ = load_causal_lm(data_root, backbone_cfg, device)
    teacher = build_teacher(cfg, student, device)
    train_loader = build_dataloader(cfg, "train", tokenizer, tokenizer_name)
    validation_loader = build_dataloader(cfg, "validation", tokenizer, tokenizer_name)
    _, data_metadata = build_token_cache(cfg, tokenizer, tokenizer_name)
    logger.info(
        "DATASET_READY | cache=%s | packed_tokens=%d | seq_len=%d | train_batches=%d | "
        "heldout_sequences=%d",
        data_metadata["cache_key"],
        data_metadata["total_tokens_packed"],
        data_metadata["seq_len"],
        len(train_loader),
        len(validation_loader.dataset),
    )
    metrics["data"] = data_metadata

    metrics["original"] = _wikitext_splits(
        "original", student, tokenizer, paper_dir, eval_cfg
    )
    original_validation = metrics["original"]["wikitext_validation"]["word_perplexity"]
    record = compress_projections_svd(
        student,
        require(compression_cfg, "rank_allocation"),
        target_total_params=int(require(compression_cfg, "target_total_params")),
    )
    metrics["compression"] = record
    metrics["compressed"] = _wikitext_splits(
        "compressed", student, tokenizer, paper_dir, eval_cfg
    )
    factors = [
        parameter
        for module in student.modules()
        if isinstance(module, LowRankLinear)
        for parameter in module.parameters()
    ]
    for parameter in factors:
        parameter.requires_grad_(True)
    metrics["parameters"] = {
        "total": int(sum(p.numel() for p in student.parameters())),
        "healed_trainable": int(sum(p.numel() for p in factors)),
    }

    checkpoints: list[dict] = []

    def stopping_rule(step: int) -> bool:
        split_cfg = dict(eval_cfg, tasks=["wikitext"], wikitext_split="validation")
        result = _run_benchmarks(
            f"healing_step_{step}", student, tokenizer, paper_dir, split_cfg
        )
        student.train()
        ppl = result["wikitext_validation"]["word_perplexity"]
        ratio = float(ppl) / float(original_validation)
        checkpoints.append(
            {"step": step, "wikitext_validation_word_ppl": ppl, "ratio": ratio}
        )
        logger.info(
            "HEALING_CHECKPOINT | step=%d | validation_word_ppl=%.4f | ratio=%.4f | target=%.4f",
            step,
            ppl,
            ratio,
            target_ratio,
        )
        if step % checkpoint_every_steps == 0:
            checkpoint_record = dict(
                record,
                healed=True,
                healing_steps=step,
                checkpoint=True,
                wikitext_validation_ratio=ratio,
            )
            save_compressed(student, checkpoint_record, run_dir / "backbone_checkpoint")
            logger.info(
                "Wrote artifact backbone_checkpoint/factors.safetensors | step=%d", step
            )
        return ratio <= target_ratio

    student.train()
    result = train_adapters(
        student,
        factors,
        teacher,
        train_loader,
        validation_loader,
        cfg,
        device,
        int(tokenizer.eos_token_id),
        on_evaluation=stopping_rule,
    )
    student.eval()
    for parameter in factors:
        parameter.requires_grad_(False)
    _write_losses(run_dir / "losses.csv", result.history)
    logger.info("Wrote artifact losses.csv (%d steps)", len(result.history))
    metrics["training"] = {
        "optimizer_steps": result.optimizer_steps,
        "tokens_seen": result.tokens_seen,
        "wall_clock_seconds": result.wall_clock_seconds,
        "tokens_per_second": result.tokens_seen / max(result.wall_clock_seconds, 1e-9),
        "final_train_loss": result.history[-1]["loss"],
        "heldout": result.validation,
        "losses_path": "losses.csv",
    }
    metrics["healing"] = {
        "target_ppl_ratio": target_ratio,
        "target_reached": result.stopped_early,
        "checkpoints": checkpoints,
        "stopped_at_step": result.optimizer_steps,
    }
    logger.info(
        "TRAINING_COMPLETED | steps=%d | tokens=%d | wall_clock_s=%.1f | tokens_per_s=%.1f | target_reached=%s",
        result.optimizer_steps,
        result.tokens_seen,
        result.wall_clock_seconds,
        metrics["training"]["tokens_per_second"],
        result.stopped_early,
    )
    metrics["healed"] = _wikitext_splits(
        "healed", student, tokenizer, paper_dir, eval_cfg
    )
    healed = metrics["healed"]
    metrics["degradation"] = {
        split: float(healed[f"wikitext_{split}"]["word_perplexity"])
        / float(metrics["original"][f"wikitext_{split}"]["word_perplexity"])
        for split in ("validation", "test")
    }
    logger.info("DEGRADATION | %s", metrics["degradation"])

    # Factors are stored in the backbone dtype; load_compressed rebuilds them
    # on a freshly loaded original model.
    record = dict(record, healed=True, healing_steps=result.optimizer_steps)
    written = save_compressed(student, record, run_dir / "backbone")
    metrics["backbone_files"] = [str(path.relative_to(run_dir)) for path in written]
    logger.info("Wrote artifacts %s", ", ".join(metrics["backbone_files"]))
    export_dirname = compression_cfg.get("export_dirname")
    if export_dirname and (result.stopped_early or export_when_target_missed):
        export_dir = paper_dir / export_dirname
        export_dir.mkdir(parents=True, exist_ok=True)
        for path in written:
            shutil.copy2(path, export_dir / path.name)
        metrics["exported_to"] = str(export_dir)
        metrics["exported_with_target_reached"] = result.stopped_early
        logger.info("Exported healed backbone to %s", export_dir)


def train_and_evaluate(cfg: dict[str, Any], run_dir: Path) -> None:
    """Run one configured experiment.

    Parameters
    ----------
    cfg : dict
        Resolved configuration (defaults, overlay config and CLI flags).
    run_dir : pathlib.Path
        Timestamped run directory created by the shared runtime.

    Raises
    ------
    KeyError
        If a required config key is missing.
    """
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    level_name = str(require(cfg, "logging.level")).lower()
    configure_logging(run_dir / "run.log", level=_LOG_LEVELS[level_name])

    config_path = run_dir / "config_snapshot.json"
    if not config_path.exists():
        config_path.write_text(
            json.dumps(cfg, indent=2, default=_json_default), encoding="utf-8"
        )

    status = _initial_status(cfg, run_dir, config_path)
    write_json(run_dir / "run_status.json", status)
    kind = require_choice(cfg, "experiment.kind", EXPERIMENT_KINDS)
    logger.info(
        "RUN_STARTED | run_id=%s | experiment=%s | kind=%s | seed=%s | device=%s",
        run_dir.name,
        require(cfg, "experiment.id"),
        kind,
        cfg.get("seed"),
        cfg.get("device"),
    )
    try:
        metrics: dict[str, Any] = {
            "experiment": require(cfg, "experiment"),
            "seed": require(cfg, "seed"),
        }
        if kind == "train_adapter":
            _train_adapter_experiment(cfg, run_dir, metrics)
        elif kind == "heal_backbone":
            _heal_backbone_experiment(cfg, run_dir, metrics)
        else:
            _compress_backbone_experiment(cfg, run_dir, metrics)

        metrics_path = run_dir / "metrics.json"
        write_json(metrics_path, json.loads(json.dumps(metrics, default=_json_default)))
        logger.info("METRICS_WRITTEN | path=metrics.json")
        status.update(
            status="COMPLETED",
            completed_at=utc_now(),
            metrics_path="metrics.json",
            metrics_sha256=sha256(metrics_path),
        )
        write_json(run_dir / "run_status.json", status)
        logger.info("RUN_COMPLETED | run_id=%s", run_dir.name)
    except Exception as exc:
        status.update(
            status="FAILED",
            completed_at=utc_now(),
            error={"type": type(exc).__name__, "message": str(exc)},
        )
        write_json(run_dir / "run_status.json", status)
        logger.exception("RUN_FAILED | run_id=%s", run_dir.name)
        raise
