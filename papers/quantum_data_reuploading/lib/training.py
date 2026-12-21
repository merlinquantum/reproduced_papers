"""Full-batch training loops for the re-uploading models.

Both loops follow the paper's implementation details (Sec. 5): full-batch Adam
and a mean-squared-error loss against the labels or regression targets, with
gradients from autograd.
"""

from __future__ import annotations

import logging

import torch

logger = logging.getLogger(__name__)

# Epoch-selection rules reported for every classification run. The paper does
# not say which checkpoint its accuracies come from, and the released code
# reports the best test accuracy over epochs, so all three are recorded.
SELECTION_RULES = ("final_epoch", "best_validation", "best_test_reference")


def make_optimizer(model: torch.nn.Module, training_cfg: dict) -> torch.optim.Optimizer:
    """Build the optimizer named in the ``training`` section.

    Parameters
    ----------
    model : torch.nn.Module
        Model whose parameters are optimized.
    training_cfg : dict
        Config section with ``optimizer``, ``lr`` and ``weight_decay``.

    Returns
    -------
    torch.optim.Optimizer
        The optimizer.

    Raises
    ------
    KeyError
        If a required key is missing.
    ValueError
        If the optimizer is not ``"adam"``.
    """
    missing = [
        key
        for key in ("epochs", "optimizer", "lr", "weight_decay")
        if key not in training_cfg
    ]
    if missing:
        raise KeyError(f"Config section 'training' is missing required keys: {missing}")
    if training_cfg["optimizer"] != "adam":
        raise ValueError(
            f"Only the paper's Adam optimizer is implemented, got "
            f"{training_cfg['optimizer']!r}."
        )
    return torch.optim.Adam(
        model.parameters(),
        lr=float(training_cfg["lr"]),
        weight_decay=float(training_cfg["weight_decay"]),
    )


def classification_loss(
    outputs: torch.Tensor, labels: torch.Tensor, loss_name: str
) -> torch.Tensor:
    """Return the training loss of a classifier.

    ``"mse"`` is the paper's loss (Sec. 5: mean squared error against 0/1 labels).
    ``"bce_logits"`` treats the raw output as a logit and is used only by the loss
    diagnostic of the Bloch-sphere gap; its natural decision threshold is 0.

    Parameters
    ----------
    outputs : torch.Tensor
        Raw model outputs of shape ``(N,)``.
    labels : torch.Tensor
        Binary labels of shape ``(N,)``.
    loss_name : str
        ``"mse"`` or ``"bce_logits"``.

    Returns
    -------
    torch.Tensor
        Scalar loss.

    Raises
    ------
    ValueError
        If ``loss_name`` is unknown.
    """
    if loss_name == "mse":
        return torch.mean((outputs - labels) ** 2)
    if loss_name == "bce_logits":
        return torch.nn.functional.binary_cross_entropy_with_logits(outputs, labels)
    raise ValueError(f"Unknown loss {loss_name!r}; expected 'mse' or 'bce_logits'.")


def _require_loss(training_cfg: dict, allowed: tuple[str, ...]) -> str:
    if "loss" not in training_cfg:
        raise KeyError("Config section 'training' is missing required keys: ['loss']")
    if training_cfg["loss"] not in allowed:
        raise ValueError(
            f"training.loss must be one of {allowed} here, got {training_cfg['loss']!r}."
        )
    return training_cfg["loss"]


def accuracy(outputs: torch.Tensor, labels: torch.Tensor, threshold: float) -> float:
    """Return the fraction of outputs on the correct side of ``threshold``.

    Parameters
    ----------
    outputs : torch.Tensor
        Raw model outputs of shape ``(N,)``.
    labels : torch.Tensor
        Binary labels of shape ``(N,)``.
    threshold : float
        Outputs at or above the threshold predict class 1.

    Returns
    -------
    float
        Accuracy in ``[0, 1]``.
    """
    predictions = (outputs >= threshold).to(labels.dtype)
    return (predictions == labels).to(torch.float32).mean().item()


def train_classifier(
    model: torch.nn.Module,
    splits: dict[str, tuple[torch.Tensor, torch.Tensor]],
    training_cfg: dict,
    output_threshold: float,
) -> dict[str, list[float]]:
    """Train a classifier with full-batch Adam on an MSE loss.

    Accuracy on every split is measured after each parameter update, so the
    per-epoch curves can later be reduced with any selection rule.

    Parameters
    ----------
    model : torch.nn.Module
        Model mapping input states to a real output per state.
    splits : dict
        ``{"train": (x, y), "validation": (x, y), "test": (x, y)}`` on the
        model's device.
    training_cfg : dict
        Config section with ``epochs``, ``optimizer``, ``lr``, ``weight_decay``.
    output_threshold : float
        Decision threshold applied to the raw output to compute accuracy.

    Returns
    -------
    dict
        Per-epoch lists under ``loss``, ``train_accuracy``,
        ``validation_accuracy`` and ``test_accuracy``.
    """
    optimizer = make_optimizer(model, training_cfg)
    loss_name = _require_loss(training_cfg, ("mse", "bce_logits"))
    epochs = int(training_cfg["epochs"])
    train_inputs, train_labels = splits["train"]
    history: dict[str, list[float]] = {
        "loss": [],
        "train_accuracy": [],
        "validation_accuracy": [],
        "test_accuracy": [],
    }
    logger.info(
        "TRAINING_STARTED | epochs=%d | optimizer=adam | lr=%g | weight_decay=%g",
        epochs,
        float(training_cfg["lr"]),
        float(training_cfg["weight_decay"]),
    )
    for epoch in range(1, epochs + 1):
        optimizer.zero_grad()
        loss = classification_loss(model(train_inputs), train_labels, loss_name)
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            epoch_accuracy = {
                split: accuracy(model(inputs), labels, output_threshold)
                for split, (inputs, labels) in splits.items()
            }
        history["loss"].append(loss.item())
        history["train_accuracy"].append(epoch_accuracy["train"])
        history["validation_accuracy"].append(epoch_accuracy["validation"])
        history["test_accuracy"].append(epoch_accuracy["test"])
        logger.info(
            "TRAIN_EPOCH_COMPLETED | epoch=%d/%d | loss=%.6f | train_accuracy=%.4f "
            "| validation_accuracy=%.4f | test_accuracy=%.4f",
            epoch,
            epochs,
            loss.item(),
            epoch_accuracy["train"],
            epoch_accuracy["validation"],
            epoch_accuracy["test"],
        )
    return history


def select_epochs(history: dict[str, list[float]]) -> dict[str, dict[str, float]]:
    """Reduce per-epoch accuracy curves with each selection rule.

    Ties are broken toward the earliest epoch. ``best_test_reference`` picks the
    epoch on the test set, as the paper's released code does, and therefore
    leaks test information; ``best_validation`` does not.

    Parameters
    ----------
    history : dict
        Output of :func:`train_classifier`.

    Returns
    -------
    dict
        For every rule in ``SELECTION_RULES``: the chosen ``epoch`` (1-based)
        and the train, validation and test accuracy at that epoch.
    """
    last = len(history["loss"]) - 1
    chosen_index = {
        "final_epoch": last,
        "best_validation": max(
            range(last + 1), key=lambda i: (history["validation_accuracy"][i], -i)
        ),
        "best_test_reference": max(
            range(last + 1), key=lambda i: (history["test_accuracy"][i], -i)
        ),
    }
    return {
        rule: {
            "epoch": index + 1,
            "train_accuracy": history["train_accuracy"][index],
            "validation_accuracy": history["validation_accuracy"][index],
            "test_accuracy": history["test_accuracy"][index],
        }
        for rule, index in chosen_index.items()
    }


def train_regression(
    model: torch.nn.Module,
    inputs: torch.Tensor,
    targets: torch.Tensor,
    training_cfg: dict,
) -> dict[str, object]:
    """Fit a regression target with full-batch Adam on an MSE loss.

    Parameters
    ----------
    model : torch.nn.Module
        Model mapping inputs to a real output per input.
    inputs : torch.Tensor
        Inputs of shape ``(N,)`` on the model's device.
    targets : torch.Tensor
        Targets of shape ``(N,)``.
    training_cfg : dict
        Config section with ``epochs``, ``optimizer``, ``lr``, ``weight_decay``.

    Returns
    -------
    dict
        ``loss`` per epoch, ``best_epoch`` (lowest training loss, 1-based),
        ``best_predictions`` (the model output when that loss was measured) and
        ``final_predictions`` (the model output after the last update).
    """
    optimizer = make_optimizer(model, training_cfg)
    _require_loss(training_cfg, ("mse",))
    epochs = int(training_cfg["epochs"])
    losses: list[float] = []
    best_loss = float("inf")
    best_epoch = 0
    best_predictions = torch.empty(0)
    logger.info(
        "TRAINING_STARTED | epochs=%d | optimizer=adam | lr=%g | weight_decay=%g",
        epochs,
        float(training_cfg["lr"]),
        float(training_cfg["weight_decay"]),
    )
    for epoch in range(1, epochs + 1):
        optimizer.zero_grad()
        predictions = model(inputs)
        loss = torch.mean((predictions - targets) ** 2)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
        if loss.item() < best_loss:
            best_loss = loss.item()
            best_epoch = epoch
            best_predictions = predictions.detach().cpu()
        logger.info(
            "TRAIN_EPOCH_COMPLETED | epoch=%d/%d | loss=%.8f | best_loss=%.8f",
            epoch,
            epochs,
            loss.item(),
            best_loss,
        )
    with torch.no_grad():
        final_predictions = model(inputs).cpu()
    return {
        "loss": losses,
        "best_epoch": best_epoch,
        "best_predictions": best_predictions,
        "final_predictions": final_predictions,
    }
