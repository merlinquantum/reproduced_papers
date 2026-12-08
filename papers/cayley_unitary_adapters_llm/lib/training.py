"""Adapter training with supervised fine-tuning plus online distillation.

Loss (Methods, "Training procedure")::

    L = alpha_KD * L_KD + beta * L_CE,   alpha_KD = 0.1, beta = 2.0, T = 1.5

``L_CE`` is next-token cross-entropy on every position. ``L_KD`` is the KL
divergence ``KL(softmax(t/T) || softmax(s/T))`` between teacher and student
logits, multiplied by ``T**2`` (standard Hinton scaling; the paper does not
state the scaling, LOG.md Phase 2 assumptions) and averaged over positions
whose *target* token is not EOS. The paper's collator keeps EOS in the CE loss
and masks it in the distillation loss; with packed sequences there is no
padding, so this mask is the only one applied.

Optimiser (not stated in the paper, LOG.md R2): AdamW on adapter parameters
only, linear warmup then linear decay to zero.

Memory (Llama-3.1-8B on a 23 GB L4): ``training.loss_chunk_positions`` computes
the same CE and KD sums a slice of positions at a time, each slice under
activation checkpointing, so the ``(positions, vocab)`` float32 logits of
student and teacher are never held for the whole sequence. ``null`` keeps the
original single-pass computation (all SmolLM2 runs).
"""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from torch.utils.data import DataLoader

from .backbone import Teacher
from .config_access import require

logger = logging.getLogger(__name__)


@dataclass
class TrainingResult:
    """History and summary of one adapter training run."""

    optimizer_steps: int
    tokens_seen: int
    wall_clock_seconds: float
    history: list[dict] = field(default_factory=list)
    validation: list[dict] = field(default_factory=list)
    stopped_early: bool = False


def distillation_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    target_ids: torch.Tensor,
    eos_token_id: int,
    temperature: float,
) -> torch.Tensor:
    """Temperature-scaled KL(teacher || student), EOS targets masked.

    Parameters
    ----------
    student_logits, teacher_logits : torch.Tensor
        Shape ``(batch, positions, vocab)``, already aligned with
        ``target_ids``.
    target_ids : torch.Tensor
        Next-token targets, shape ``(batch, positions)``.
    eos_token_id : int
        Positions whose target is EOS are excluded.
    temperature : float
        Softmax temperature ``T``.

    Returns
    -------
    torch.Tensor
        Scalar loss (``T**2``-scaled mean over unmasked positions).
    """
    mask = target_ids != eos_token_id
    if not torch.any(mask):
        return student_logits.new_zeros(())
    student_log_probs = nn.functional.log_softmax(
        student_logits[mask].float() / temperature, dim=-1
    )
    teacher_log_probs = nn.functional.log_softmax(
        teacher_logits[mask].float() / temperature, dim=-1
    )
    per_position = (
        teacher_log_probs.exp() * (teacher_log_probs - student_log_probs)
    ).sum(-1)
    return per_position.mean() * temperature**2


def _chunk_loss_sums(
    student_hidden: torch.Tensor,
    teacher_hidden: torch.Tensor | None,
    target_ids: torch.Tensor,
    student_head: nn.Module,
    teacher_head: nn.Module | None,
    eos_token_id: int,
    temperature: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """CE sum and unscaled KD sum over one slice of positions.

    Same per-position terms as ``cross_entropy`` and ``distillation_loss``;
    the caller divides by the counts and applies ``T**2``.
    """
    logits = student_head(student_hidden).float()
    ce_sum = nn.functional.cross_entropy(
        logits.reshape(-1, logits.shape[-1]), target_ids.reshape(-1), reduction="sum"
    )
    if teacher_hidden is None:
        return ce_sum, ce_sum.new_zeros(())
    mask = target_ids != eos_token_id
    teacher_logits = teacher_head(teacher_hidden).float()
    student_log_probs = nn.functional.log_softmax(logits[mask] / temperature, dim=-1)
    teacher_log_probs = nn.functional.log_softmax(
        teacher_logits[mask] / temperature, dim=-1
    )
    kd_sum = (teacher_log_probs.exp() * (teacher_log_probs - student_log_probs)).sum()
    return ce_sum, kd_sum


def _chunked_losses(
    model: nn.Module,
    teacher: Teacher,
    input_ids: torch.Tensor,
    eos_token_id: int,
    loss_cfg: dict,
    chunk_positions: int,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Mean CE and ``T**2``-scaled KD, computed in checkpointed position slices."""
    student_hidden = model.get_decoder()(input_ids=input_ids).last_hidden_state[:, :-1]
    student_head = model.get_output_embeddings()
    targets = input_ids[:, 1:]
    kd_weight = float(loss_cfg["kd_weight"])
    temperature = float(loss_cfg["kd_temperature"])
    teacher_hidden, teacher_head = None, None
    if kd_weight > 0:
        teacher_outputs = teacher.hidden_and_head(input_ids)
        if teacher_outputs is None:
            raise ValueError(
                "training.kd_weight > 0 requires a teacher (teacher.kind != 'none')"
            )
        teacher_hidden, teacher_head = teacher_outputs
        teacher_hidden = teacher_hidden[:, :-1]
    ce_sum = student_hidden.new_zeros((), dtype=torch.float32)
    kd_sum = student_hidden.new_zeros((), dtype=torch.float32)
    for start in range(0, targets.shape[1], chunk_positions):
        positions = slice(start, start + chunk_positions)
        chunk_ce, chunk_kd = checkpoint(
            _chunk_loss_sums,
            student_hidden[:, positions],
            None if teacher_hidden is None else teacher_hidden[:, positions],
            targets[:, positions],
            student_head,
            teacher_head,
            eos_token_id,
            temperature,
            use_reentrant=False,
        )
        ce_sum = ce_sum + chunk_ce
        kd_sum = kd_sum + chunk_kd
    ce = ce_sum / targets.numel()
    if teacher_hidden is None:
        return ce, None
    kd_positions = int((targets != eos_token_id).sum())
    kd = kd_sum / kd_positions * temperature**2 if kd_positions else kd_sum * 0.0
    return ce, kd


def compute_losses(
    model: nn.Module,
    teacher: Teacher,
    input_ids: torch.Tensor,
    eos_token_id: int,
    loss_cfg: dict,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Total loss and its components for one micro-batch."""
    chunk_positions = require(loss_cfg, "loss_chunk_positions")
    kd_weight = float(loss_cfg["kd_weight"])
    if chunk_positions is not None:
        ce, kd = _chunked_losses(
            model, teacher, input_ids, eos_token_id, loss_cfg, int(chunk_positions)
        )
        total = float(loss_cfg["ce_weight"]) * ce
        parts = {"ce": float(ce.detach())}
        if kd is not None:
            total = total + kd_weight * kd
            parts["kd"] = float(kd.detach())
        parts["loss"] = float(total.detach())
        return total, parts

    logits = model(input_ids=input_ids).logits[:, :-1]
    targets = input_ids[:, 1:]
    ce = nn.functional.cross_entropy(
        logits.reshape(-1, logits.shape[-1]).float(), targets.reshape(-1)
    )
    total = float(loss_cfg["ce_weight"]) * ce
    parts = {"ce": float(ce.detach())}
    if kd_weight > 0:
        teacher_logits = teacher.logits(input_ids)
        if teacher_logits is None:
            raise ValueError(
                "training.kd_weight > 0 requires a teacher (teacher.kind != 'none')"
            )
        kd = distillation_loss(
            logits,
            teacher_logits[:, :-1],
            targets,
            eos_token_id,
            float(loss_cfg["kd_temperature"]),
        )
        total = total + kd_weight * kd
        parts["kd"] = float(kd.detach())
    parts["loss"] = float(total.detach())
    return total, parts


@torch.no_grad()
def heldout_cross_entropy(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    chunk_positions: int | None = None,
) -> float:
    """Mean next-token cross-entropy on the held-out training-mix split.

    ``chunk_positions`` applies the LM head a slice of positions at a time
    (same sum, lower peak memory). Default value is None (single pass).
    """
    total_loss = 0.0
    total_tokens = 0
    for (input_ids,) in loader:
        input_ids = input_ids.to(device)
        targets = input_ids[:, 1:]
        if chunk_positions is None:
            logits = model(input_ids=input_ids).logits[:, :-1].float()
            loss = nn.functional.cross_entropy(
                logits.reshape(-1, logits.shape[-1]),
                targets.reshape(-1),
                reduction="sum",
            )
        else:
            hidden = model.get_decoder()(input_ids=input_ids).last_hidden_state[:, :-1]
            head = model.get_output_embeddings()
            loss = sum(
                _chunk_loss_sums(
                    hidden[:, start : start + chunk_positions],
                    None,
                    targets[:, start : start + chunk_positions],
                    head,
                    None,
                    0,
                    1.0,
                )[0]
                for start in range(0, targets.shape[1], chunk_positions)
            )
        total_loss += float(loss)
        total_tokens += targets.numel()
    return total_loss / total_tokens


def linear_warmup_decay(step: int, warmup_steps: int, total_steps: int) -> float:
    """LR multiplier: linear warmup to 1, then linear decay to 0."""
    if step < warmup_steps:
        return (step + 1) / warmup_steps
    remaining = max(total_steps - warmup_steps, 1)
    return max(0.0, (total_steps - step) / remaining)


def train_adapters(
    model: nn.Module,
    parameters: list[nn.Parameter],
    teacher: Teacher,
    train_loader: DataLoader,
    validation_loader: DataLoader,
    cfg: dict,
    device: torch.device,
    eos_token_id: int,
    on_evaluation: Callable[[int], bool] | None = None,
) -> TrainingResult:
    """Train the adapter parameters with KD + CE.

    Parameters
    ----------
    model : torch.nn.Module
        Backbone with adapters inserted; only ``parameters`` are updated.
    parameters : list of torch.nn.Parameter
        Trainable adapter parameters.
    teacher : Teacher
        Distillation teacher.
    train_loader, validation_loader : torch.utils.data.DataLoader
        Packed training-mix batches ``(input_ids,)``.
    cfg : dict
        Resolved config; uses the ``training`` block.
    device : torch.device
        Compute device.
    eos_token_id : int
        EOS id for the distillation mask.
    on_evaluation : callable or None
        Called with the optimizer step after every held-out evaluation;
        returning True stops training (healing stopping rule). The learning
        rate schedule still spans the full budget. Default value is None.

    Returns
    -------
    TrainingResult
        Per-optimizer-step history and held-out evaluations.
    """
    training_cfg = require(cfg, "training")
    epochs = int(require(training_cfg, "epochs"))
    accumulation = int(require(training_cfg, "grad_accumulation_steps"))
    warmup_steps = int(require(training_cfg, "warmup_steps"))
    eval_every = int(require(training_cfg, "eval_every_steps"))
    max_grad_norm = require(training_cfg, "max_grad_norm")
    chunk_positions = require(training_cfg, "loss_chunk_positions")
    if require(training_cfg, "gradient_checkpointing"):
        # Recompute decoder-layer activations in the backward pass (frozen
        # weights, so only the adapter gradients flow through the recompute).
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
        model.config.use_cache = False
    steps_per_epoch = len(train_loader) // accumulation
    total_steps = steps_per_epoch * epochs
    if total_steps < 1:
        raise ValueError(
            f"No optimizer step possible: {len(train_loader)} micro-batches per epoch "
            f"with grad_accumulation_steps={accumulation}"
        )
    if warmup_steps >= total_steps:
        raise ValueError(
            f"warmup_steps={warmup_steps} must be < total_steps={total_steps}"
        )

    optimizer = torch.optim.AdamW(
        parameters,
        lr=float(require(training_cfg, "lr")),
        betas=tuple(require(training_cfg, "adam_betas")),
        eps=float(require(training_cfg, "adam_eps")),
        weight_decay=float(require(training_cfg, "weight_decay")),
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: linear_warmup_decay(step, warmup_steps, total_steps)
    )
    result = TrainingResult(optimizer_steps=0, tokens_seen=0, wall_clock_seconds=0.0)
    effective_batch = accumulation * int(require(training_cfg, "micro_batch_size"))
    logger.info(
        "TRAINING_STARTED | epochs=%d | optimizer_steps=%d | effective_batch=%d | "
        "warmup=%d | lr=%.3g | trainable_params=%d | optimizer=adamw",
        epochs,
        total_steps,
        effective_batch,
        warmup_steps,
        float(training_cfg["lr"]),
        sum(p.numel() for p in parameters),
    )
    start = time.perf_counter()
    step = 0
    for epoch in range(1, epochs + 1):
        accumulated: dict[str, float] = {}
        micro_in_step = 0
        for micro_index, (input_ids,) in enumerate(train_loader):
            if micro_index >= steps_per_epoch * accumulation:
                break
            input_ids = input_ids.to(device)
            loss, parts = compute_losses(
                model, teacher, input_ids, eos_token_id, training_cfg
            )
            (loss / accumulation).backward()
            for key, value in parts.items():
                accumulated[key] = accumulated.get(key, 0.0) + value / accumulation
            result.tokens_seen += input_ids.numel()
            micro_in_step += 1
            if micro_in_step < accumulation:
                continue
            grad_norm = (
                float(torch.nn.utils.clip_grad_norm_(parameters, float(max_grad_norm)))
                if max_grad_norm is not None
                else float(
                    torch.linalg.vector_norm(
                        torch.stack(
                            [p.grad.norm() for p in parameters if p.grad is not None]
                        )
                    )
                )
            )
            if not math.isfinite(grad_norm) or not math.isfinite(accumulated["loss"]):
                raise FloatingPointError(
                    f"Non-finite loss/gradient at step {step + 1}: {accumulated}, grad_norm={grad_norm}"
                )
            learning_rate = scheduler.get_last_lr()[0]
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            record = {
                "step": step,
                "epoch": epoch,
                "tokens_seen": result.tokens_seen,
                "lr": learning_rate,
                "grad_norm": grad_norm,
                **accumulated,
            }
            result.history.append(record)
            logger.info(
                "TRAIN_STEP_COMPLETED | step=%d/%d | epoch=%d | loss=%.6f | ce=%.6f | kd=%s | "
                "lr=%.4g | grad_norm=%.4g | tokens=%d",
                step,
                total_steps,
                epoch,
                accumulated["loss"],
                accumulated["ce"],
                f"{accumulated['kd']:.6f}" if "kd" in accumulated else "off",
                learning_rate,
                grad_norm,
                result.tokens_seen,
            )
            accumulated = {}
            micro_in_step = 0
            if step % eval_every == 0 or step == total_steps:
                logger.info("EVALUATION_STARTED | split=heldout_mix | step=%d", step)
                heldout = heldout_cross_entropy(
                    model, validation_loader, device, chunk_positions
                )
                result.validation.append({"step": step, "heldout_ce": heldout})
                logger.info(
                    "EVALUATION_COMPLETED | split=heldout_mix | step=%d | ce=%.6f | ppl=%.4f",
                    step,
                    heldout,
                    math.exp(heldout),
                )
                if on_evaluation is not None and on_evaluation(step):
                    result.stopped_early = True
                    logger.info("TRAINING_STOPPED_EARLY | step=%d", step)
                    break
        logger.info(
            "TRAIN_EPOCH_COMPLETED | epoch=%d/%d | steps=%d", epoch, epochs, step
        )
        if result.stopped_early:
            break
    result.optimizer_steps = step
    result.wall_clock_seconds = time.perf_counter() - start
    return result
