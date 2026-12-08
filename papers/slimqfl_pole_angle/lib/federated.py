"""Federated training loop: Algorithm 1 (local training) and Algorithm 2 (SlimQFL).

A method (``lib/methods.py``) is described by its local training ``phases``
(each phase runs ``local_iterations`` (L) passes over the device's local data,
updating only its groups with SGD; SlimQFL = [["pole"], ["angle"]], Algorithm 1)
and its uplink ``messages`` (group -> 'whole' or 'small'; a group is uploaded in
a round iff the device's rate reaches that class's threshold). Groups that are
not listed are never trained or sent and keep their global initial value (e.g.
the pole of Vanilla QFL stays at 0 = Z readout).

Aggregation (Eq. 18): each group's global value is the mean over the devices
whose message for that group arrived. ``federated.aggregation``:

- 'algorithm2' (Algorithm 2 line 13, literal): the global model is updated only
  if every transmitted group was received from at least one device; otherwise
  the whole global model is kept.
- 'per_group': each group with >= 1 reception is updated; an empty group keeps
  its previous value.

Every device downloads the global model at the end of the round (perfect
downlink, Sec. 5.1); a device whose upload failed loses its local update.
"""

from __future__ import annotations

import logging

import numpy as np
import torch
import torch.nn.functional as F

from .channel import UplinkChannel
from .methods import resolve_method

logger = logging.getLogger(__name__)


def learning_rate_at_round(base_lr: float, decay: float, round_index: int) -> float:
    """Inverse-time decay eta_t = eta_0 / (1 + decay * t) (form not stated in the paper)."""
    return base_lr / (1.0 + decay * round_index)


def validate_method(model, phases: list[list[str]], messages: dict[str, str]) -> None:
    """Check that phases and messages reference known groups consistently.

    Raises
    ------
    ValueError
        If a group is unknown, or a trained group is never uploaded.
    """
    known = set(model.group_names)
    trained = {group for phase in phases for group in phase}
    for group in trained | set(messages):
        if group not in known:
            raise ValueError(
                f"Unknown parameter group {group!r}; model has {sorted(known)}"
            )
    for group, message in messages.items():
        if message not in ("whole", "small"):
            raise ValueError(f"Message class for {group!r} must be 'whole' or 'small'")
    missing = trained - set(messages)
    if missing:
        raise ValueError(f"Trained groups {sorted(missing)} are never uploaded")


def evaluate(
    model, global_params: dict[str, torch.Tensor], features, labels
) -> dict[str, float]:
    """Accuracy and loss of the global model on one split."""
    with torch.no_grad():
        params = {name: value.unsqueeze(0) for name, value in global_params.items()}
        logits = model.logits(params, features.unsqueeze(0))[0]
        loss = F.cross_entropy(logits, labels).item()
        predictions = logits.argmax(dim=-1)
        accuracy = (predictions == labels).double().mean().item()
    return {"accuracy": accuracy, "loss": loss, "predictions": predictions}


def classification_report(
    predictions: torch.Tensor, labels: torch.Tensor, num_classes: int
) -> dict:
    """Macro precision/recall/F1 and, for 2 classes, the positive-class (label 1) values."""
    report = {"per_class": []}
    for label in range(num_classes):
        true_positive = int(((predictions == label) & (labels == label)).sum())
        predicted = int((predictions == label).sum())
        actual = int((labels == label).sum())
        precision = true_positive / predicted if predicted else 0.0
        recall = true_positive / actual if actual else 0.0
        f1 = (
            2 * precision * recall / (precision + recall) if precision + recall else 0.0
        )
        report["per_class"].append({"precision": precision, "recall": recall, "f1": f1})
    for key in ("precision", "recall", "f1"):
        report[f"macro_{key}"] = float(
            np.mean([entry[key] for entry in report["per_class"]])
        )
    if num_classes == 2:
        for key in ("precision", "recall", "f1"):
            report[f"positive_{key}"] = report["per_class"][1][key]
    return report


def train_federated(cfg: dict, data, model, seed: int, device: torch.device) -> dict:
    """Run the configured federated training and return history and final state.

    Parameters
    ----------
    cfg : dict
        Resolved configuration.
    data : lib.data.FederatedData
        Device shards and evaluation splits.
    model : QSNN | MLP | LogisticRegression
        Device-batched model.
    seed : int
        Run seed (init, batch order and channel sub-streams).
    device : torch.device
        Torch device.

    Returns
    -------
    dict
        ``history`` (per-round lists), ``final_parameters``, ``channel_summary``,
        ``reception_totals``, ``final_report``, ``method``.
    """
    training_cfg = cfg["training"]
    federated_cfg = cfg["federated"]
    method = resolve_method(cfg)
    phases = method["phases"]
    messages = method["messages"]
    rule = federated_cfg["aggregation"]
    if rule not in ("algorithm2", "per_group"):
        raise ValueError(f"Unknown aggregation rule {rule!r}")
    validate_method(model, phases, messages)

    num_devices = int(federated_cfg["num_devices"])
    rounds = int(training_cfg["epochs"])
    passes = int(training_cfg["local_iterations"])
    batch_size = int(training_cfg["batch_size"])
    per_device = data.device_features.shape[1]
    if per_device % batch_size:
        raise ValueError(
            f"samples_per_device {per_device} is not a multiple of batch size {batch_size}"
        )
    batches_per_pass = per_device // batch_size

    init_generator = torch.Generator().manual_seed(int(seed) * 1_000_003 + 11)
    global_params = {
        name: value.to(device)
        for name, value in model.init_parameters(init_generator, cfg["model"]).items()
    }
    batch_generator = torch.Generator().manual_seed(int(seed) * 1_000_003 + 29)
    channel = UplinkChannel(cfg["channel"], seed, num_devices, rounds)

    device_features = data.device_features.to(device)
    device_labels = data.device_labels.to(device)
    test_features = data.test_features.to(device)
    test_labels = data.test_labels.to(device)
    validation_features = data.validation_features.to(device)
    validation_labels = data.validation_labels.to(device)
    device_rows = torch.arange(num_devices, device=device).unsqueeze(1)

    transmitted = list(messages)
    history = {
        "round": [],
        "lr": [],
        "train_loss": [],
        "test_accuracy": [],
        "test_loss": [],
        "validation_accuracy": [],
        "global_updated": [],
        "receptions": {group: [] for group in transmitted},
    }
    initial = evaluate(model, global_params, test_features, test_labels)
    initial_validation = evaluate(
        model, global_params, validation_features, validation_labels
    )
    logger.info(
        "EVALUATION_COMPLETED | round=0 (initial global model) | split=test | accuracy=%.6f | "
        "validation_accuracy=%.6f",
        initial["accuracy"],
        initial_validation["accuracy"],
    )
    logger.info(
        "TRAINING_STARTED | rounds=%d | devices=%d | local_iterations=%d | batch=%d | phases=%s | "
        "messages=%s | aggregation=%s | optimizer=sgd",
        rounds,
        num_devices,
        passes,
        batch_size,
        phases,
        messages,
        rule,
    )

    for round_index in range(rounds):
        lr = learning_rate_at_round(
            training_cfg["lr"], training_cfg["lr_decay"], round_index
        )
        local = {
            name: value.unsqueeze(0).expand(num_devices, *value.shape).clone()
            for name, value in global_params.items()
        }
        last_loss = float("nan")
        for phase in phases:
            for name in local:
                local[name].requires_grad_(name in phase)
            for _ in range(passes):
                order = torch.argsort(
                    torch.rand(num_devices, per_device, generator=batch_generator),
                    dim=1,
                )
                order = order.to(device)
                pass_losses = []
                for batch_index in range(batches_per_pass):
                    index = order[
                        :, batch_index * batch_size : (batch_index + 1) * batch_size
                    ]
                    features = device_features[device_rows, index]
                    labels = device_labels[device_rows, index]
                    logits = model.logits(local, features)
                    # Sum over devices of each device's mean loss: every device's
                    # parameters receive exactly its own mini-batch gradient.
                    per_device_loss = (
                        F.cross_entropy(
                            logits.reshape(-1, logits.shape[-1]),
                            labels.reshape(-1),
                            reduction="none",
                        )
                        .reshape(num_devices, batch_size)
                        .mean(dim=1)
                    )
                    loss = per_device_loss.sum()
                    gradients = torch.autograd.grad(
                        loss, [local[name] for name in phase]
                    )
                    with torch.no_grad():
                        for name, gradient in zip(phase, gradients):
                            local[name] -= lr * gradient
                    pass_losses.append(per_device_loss.mean().item())
                last_loss = float(np.mean(pass_losses))
        for name in local:
            local[name] = local[name].detach()

        receptions = {}
        for group in transmitted:
            receptions[group] = channel.received(round_index, messages[group])
            history["receptions"][group].append(int(receptions[group].sum()))
        empty_groups = [group for group in transmitted if not receptions[group].any()]
        updated = not (rule == "algorithm2" and empty_groups)
        if updated:
            for group in transmitted:
                mask = torch.as_tensor(receptions[group], device=device)
                if mask.any():
                    global_params[group] = local[group][mask].mean(dim=0)

        test = evaluate(model, global_params, test_features, test_labels)
        validation = evaluate(
            model, global_params, validation_features, validation_labels
        )
        history["round"].append(round_index + 1)
        history["lr"].append(lr)
        history["train_loss"].append(last_loss)
        history["test_accuracy"].append(test["accuracy"])
        history["test_loss"].append(test["loss"])
        history["validation_accuracy"].append(validation["accuracy"])
        history["global_updated"].append(bool(updated))
        logger.info(
            "TRAIN_EPOCH_COMPLETED | round=%d/%d | lr=%.6g | train_loss=%.6f | receptions=%s | updated=%s",
            round_index + 1,
            rounds,
            lr,
            last_loss,
            {group: history["receptions"][group][-1] for group in transmitted},
            updated,
        )
        logger.info(
            "EVALUATION_COMPLETED | round=%d | split=test | accuracy=%.6f | loss=%.6f | "
            "validation_accuracy=%.6f",
            round_index + 1,
            test["accuracy"],
            test["loss"],
            validation["accuracy"],
        )

    final = evaluate(model, global_params, test_features, test_labels)
    report = classification_report(final["predictions"], test_labels, data.num_classes)
    reception_totals = {
        group: {
            "messages_received": int(sum(values)),
            "fraction_received": float(sum(values)) / (rounds * num_devices),
            "rounds_with_none": int(sum(1 for value in values if value == 0)),
        }
        for group, values in history["receptions"].items()
    }
    return {
        "history": history,
        "initial_test_accuracy": initial["accuracy"],
        "initial_validation_accuracy": initial_validation["accuracy"],
        "final_parameters": {
            name: value.cpu() for name, value in global_params.items()
        },
        "channel_summary": channel.summary(),
        "reception_totals": reception_totals,
        "fraction_rounds_updated": float(np.mean(history["global_updated"])),
        "final_report": report,
        "method": method,
    }
