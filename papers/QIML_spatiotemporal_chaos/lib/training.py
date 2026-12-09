"""Training loop for the Koopman predictor with optional prior regularisation.

Objective per batch (released KS script, LOG.md D7/D8)::

    L = MSE_sum(û_{t+1}, u_{t+1}) + MSE_sum(ψ(φ(u_t)), u_t)
        + λ_unitary ‖KᵀK − I‖²_F
        + λ_kl · KL + λ_mmd · "MMD" + λ_peak · peak         (prior arms only)

Adam with weight decay and a StepLR schedule. The checkpoint with the lowest
validation one-step MSE is kept (released selection rule, applied to the
validation split rather than a test split).
"""

from __future__ import annotations

import copy
import logging
import time
from typing import Any

import torch
from torch.utils.data import DataLoader

from .prior_losses import prior_terms

logger = logging.getLogger(__name__)


def _prior_weight_total(
    prior_values: dict[str, torch.Tensor], loss_cfg: dict
) -> torch.Tensor:
    return (
        float(loss_cfg["lambda_kl"]) * prior_values["kl"]
        + float(loss_cfg["lambda_mmd"]) * prior_values["mmd"]
        + float(loss_cfg["lambda_peak"]) * prior_values["peak"]
    )


def prior_gradient_reachability(
    model: torch.nn.Module,
    inputs: torch.Tensor,
    prior_probs: torch.Tensor,
    value_centers: torch.Tensor,
    loss_cfg: dict,
) -> dict[str, float]:
    """Gradient norm of each prior term with respect to the predictor parameters.

    A zero norm means the term cannot influence training (the D6 question).

    Returns
    -------
    dict
        ``{"kl": ‖∇KL‖, "mmd": ‖∇MMD‖, "peak": ‖∇peak‖}`` over trainable parameters.
    """
    params = [p for p in model.parameters() if p.requires_grad]
    norms = {}
    for name in ("kl", "mmd", "peak"):
        values = prior_terms(model, inputs, prior_probs, value_centers, loss_cfg)
        term = values[name]
        if not term.requires_grad:
            norms[name] = 0.0
            continue
        grads = torch.autograd.grad(term, params, allow_unused=True)
        squared = sum(float(g.pow(2).sum()) for g in grads if g is not None)
        norms[name] = squared**0.5
    return norms


def reachability_batch(train_loader: DataLoader, advance_loader: bool) -> torch.Tensor:
    """Inputs of the first training batch, used for the reachability check.

    Drawing a batch with ``next(iter(train_loader))`` advances the loader's seeded
    shuffling generator. Up to 2026-12-09 this happened in prior arms only, so a
    prior arm and the no-prior arm with the same seed saw different minibatch
    orders (LOG.md, "Data-order pairing fix"). With ``advance_loader=False`` the
    generator state is restored, so the training loop then sees the same batch
    order as the no-prior arm, starting with the batch returned here.

    Parameters
    ----------
    train_loader : torch.utils.data.DataLoader
        Training loader built with an explicit ``generator``.
    advance_loader : bool
        ``True`` reproduces the historical behaviour (generator advanced).

    Returns
    -------
    torch.Tensor
        Inputs of the first batch.

    Raises
    ------
    ValueError
        If the loader has no explicit generator, so its state cannot be restored.
    """
    if advance_loader:
        return next(iter(train_loader))[0]
    generator = train_loader.generator
    if generator is None:
        raise ValueError(
            "train_loader needs an explicit generator to restore its state"
        )
    state = generator.get_state()
    inputs = next(iter(train_loader))[0]
    generator.set_state(state)
    return inputs


@torch.no_grad()
def validation_one_step_mse(
    model: torch.nn.Module, loader: DataLoader, device: torch.device
) -> float:
    """Mean squared one-step error per element on a loader."""
    model.eval()
    total, count = 0.0, 0
    for inputs, targets in loader:
        prediction = model(inputs.to(device))[0]
        total += float(torch.sum((prediction - targets.to(device)) ** 2))
        count += targets.numel()
    return total / count


def train_predictor(
    model: torch.nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    prior_probs: torch.Tensor | None,
    value_centers: torch.Tensor,
    training_cfg: dict,
    loss_cfg: dict,
    device: torch.device,
) -> dict[str, Any]:
    """Train the predictor and restore the best-validation checkpoint.

    Parameters
    ----------
    model : torch.nn.Module
        Predictor already on ``device``.
    train_loader, val_loader : torch.utils.data.DataLoader
        One-step pair loaders.
    prior_probs : torch.Tensor or None
        Prior over fine value bins on ``device``; ``None`` for the no-prior arm.
    value_centers : torch.Tensor
        Fine value-bin centres on ``device``.
    training_cfg : dict
        ``training`` section (``epochs``, ``lr``, ``weight_decay``,
        ``scheduler_step``, ``scheduler_gamma``, ``log_every_batches``;
        prior arms also need ``reachability_advances_loader``).
    loss_cfg : dict
        ``loss`` section (lambdas and prior-term settings).
    device : torch.device
        Compute device.

    Returns
    -------
    dict
        History per epoch, best epoch, gradient-reachability diagnostic and timing.
    """
    epochs = int(training_cfg["epochs"])
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(training_cfg["lr"]),
        weight_decay=float(training_cfg["weight_decay"]),
    )
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer,
        step_size=int(training_cfg["scheduler_step"]),
        gamma=float(training_cfg["scheduler_gamma"]),
    )
    use_prior = prior_probs is not None
    lambda_unitary = float(loss_cfg["lambda_unitary"])

    reachability = None
    if use_prior:
        key = "reachability_advances_loader"
        if key not in training_cfg:
            raise ValueError(
                f"training.{key} is required for prior arms: false keeps the "
                "no-prior arm's minibatch order, true reproduces runs before 2026-12-09"
            )
        first_inputs = reachability_batch(train_loader, bool(training_cfg[key]))
        reachability = prior_gradient_reachability(
            model, first_inputs.to(device), prior_probs, value_centers, loss_cfg
        )
        logger.info(
            "PRIOR_GRADIENT_REACHABILITY | kl=%.4e | mmd=%.4e | peak=%.4e | variant=%s | detach=%s",
            reachability["kl"],
            reachability["mmd"],
            reachability["peak"],
            loss_cfg["prior_variant"],
            loss_cfg["detach_prior_input"],
        )

    history: list[dict[str, float]] = []
    best = {"epoch": 0, "val_one_step_mse": float("inf"), "state": None}
    started = time.perf_counter()
    logger.info(
        "TRAINING_STARTED | epochs=%d | optimizer=adam | lr=%g | batches_per_epoch=%d | prior=%s",
        epochs,
        float(training_cfg["lr"]),
        len(train_loader),
        use_prior,
    )
    for epoch in range(1, epochs + 1):
        model.train()
        sums = {
            "pred": 0.0,
            "identity": 0.0,
            "kl": 0.0,
            "mmd": 0.0,
            "peak": 0.0,
            "unitary": 0.0,
            "total": 0.0,
        }
        n_batches = 0
        for batch_index, (inputs, targets) in enumerate(train_loader, start=1):
            inputs, targets = inputs.to(device), targets.to(device)
            prediction, reconstruction = model(inputs)
            loss_pred = torch.sum((prediction - targets) ** 2)
            loss_identity = torch.sum((reconstruction - inputs) ** 2)
            loss = loss_pred + loss_identity
            if lambda_unitary > 0:
                loss_unitary = model.unitary_penalty()
                loss = loss + lambda_unitary * loss_unitary
                sums["unitary"] += float(loss_unitary.detach())
            if use_prior:
                values = prior_terms(
                    model, inputs, prior_probs, value_centers, loss_cfg
                )
                loss = loss + _prior_weight_total(values, loss_cfg)
                for name in ("kl", "mmd", "peak"):
                    sums[name] += float(values[name].detach())
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            sums["pred"] += float(loss_pred.detach())
            sums["identity"] += float(loss_identity.detach())
            sums["total"] += float(loss.detach())
            n_batches += 1
            if batch_index % int(training_cfg["log_every_batches"]) == 0:
                logger.debug(
                    "TRAIN_BATCH | epoch=%d | batch=%d | loss=%.6e",
                    epoch,
                    batch_index,
                    loss.item(),
                )
        current_lr = optimizer.param_groups[0]["lr"]
        scheduler.step()
        val_mse = validation_one_step_mse(model, val_loader, device)
        record = {key: value / n_batches for key, value in sums.items()}
        record.update(
            epoch=epoch,
            lr=current_lr,
            val_one_step_mse=val_mse,
            elapsed_s=time.perf_counter() - started,
        )
        history.append(record)
        logger.info(
            "TRAIN_EPOCH_COMPLETED | epoch=%d/%d | loss=%.6e | pred=%.6e | kl=%.4e | mmd=%.4e | val_one_step_mse=%.6e | lr=%.3g",
            epoch,
            epochs,
            record["total"],
            record["pred"],
            record["kl"],
            record["mmd"],
            val_mse,
            current_lr,
        )
        if val_mse < best["val_one_step_mse"]:
            best = {
                "epoch": epoch,
                "val_one_step_mse": val_mse,
                "state": copy.deepcopy(model.state_dict()),
            }
            logger.info(
                "CHECKPOINT_SELECTED | epoch=%d | val_one_step_mse=%.6e", epoch, val_mse
            )

    model.load_state_dict(best["state"])
    logger.info(
        "TRAINING_COMPLETED | best_epoch=%d | val_one_step_mse=%.6e",
        best["epoch"],
        best["val_one_step_mse"],
    )
    return {
        "history": history,
        "best_epoch": best["epoch"],
        "best_val_one_step_mse": best["val_one_step_mse"],
        "prior_gradient_reachability": reachability,
        "train_seconds": time.perf_counter() - started,
    }
