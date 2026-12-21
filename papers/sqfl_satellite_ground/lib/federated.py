"""Federated training: local updates (Algorithm 1) and aggregation (Eq. 21).

One round:

1. every device starts from the current global parameters and trains locally
   (``pole_to_angle``: pole first with the angle frozen, then angle with the
   pole frozen, ``T_Local`` passes each; Algorithm 1 and Eq. 13);
2. the channel decides which parameter groups of which devices reach the
   server (``UplinkChannel``);
3. each group is averaged over the devices that delivered it (Eq. 21); a group
   no device delivered keeps its previous global value.

``standalone`` (Fig. 7) skips steps 2-3: every device keeps training its own
model and the reported accuracy is the mean over devices.
"""

from __future__ import annotations

import logging

import numpy as np
import torch

from .channel import UplinkChannel

logger = logging.getLogger(__name__)

_SHUFFLE_STREAM = 104729  # fixed sub-stream id for local mini-batch order
_EVAL_CHUNK = 2048


def learning_rate_at_round(base_lr: float, decay: float, round_index: int) -> float:
    """Return ``eta_t = base_lr / (1 + decay * t)`` for round ``t`` (0-based)."""
    return base_lr / (1.0 + decay * round_index)


def training_phases(local_training: str, model) -> list[tuple[str, ...]]:
    """Return the ordered parameter groups trained in each local phase.

    Parameters
    ----------
    local_training : str
        ``pole_to_angle`` (Algorithm 1), ``joint``, ``angle_only`` or
        ``slimmable_joint``.
    model : SlimmableQNN, SlimmableMLP or LinearSoftmax
        Model whose groups are trained.

    Returns
    -------
    list of tuple of str
        One tuple of group names per phase.

    Raises
    ------
    ValueError
        If the training rule does not fit the model.
    """
    groups = tuple(model.groups)
    if local_training == "pole_to_angle":
        if groups != ("pole", "angle") or "pole" not in model.trainable_groups():
            raise ValueError("pole_to_angle needs an sQNN with a trainable pole")
        return [("pole",), ("angle",)]
    if local_training == "angle_only":
        if groups != ("pole", "angle") or "pole" in model.trainable_groups():
            raise ValueError("angle_only needs an sQNN with pole_trainable = false")
        return [("angle",)]
    if local_training in ("joint", "slimmable_joint"):
        if local_training == "slimmable_joint" and groups != ("narrow", "wide"):
            raise ValueError("slimmable_joint is defined for slim_mlp only")
        return [tuple(model.trainable_groups())]
    raise ValueError(f"Unknown training.local_training '{local_training}'")


def local_update(
    model,
    global_parameters: dict[str, torch.Tensor],
    features: torch.Tensor,
    labels: torch.Tensor,
    phases: list[tuple[str, ...]],
    local_epochs: int,
    batch_size: int,
    learning_rate: float,
    generator: torch.Generator,
) -> tuple[dict[str, torch.Tensor], float]:
    """Run the local training of one device for one round.

    A fresh Adam optimizer is created for every phase; in each phase only the
    listed groups receive gradients, the others are frozen (Algorithm 1).

    Returns
    -------
    tuple
        Updated detached parameters and the mean training loss of the last
        phase.
    """
    parameters = {
        name: value.detach().clone() for name, value in global_parameters.items()
    }
    num_samples = features.shape[0]
    last_phase_losses: list[float] = []
    for phase_groups in phases:
        for name in parameters:
            parameters[name].requires_grad_(name in phase_groups)
        optimizer = torch.optim.Adam(
            [parameters[name] for name in phase_groups], lr=learning_rate
        )
        last_phase_losses = []
        for _ in range(local_epochs):
            order = torch.randperm(num_samples, generator=generator).to(features.device)
            for start in range(0, num_samples, batch_size):
                batch = order[start : start + batch_size]
                optimizer.zero_grad()
                loss = model.training_loss(parameters, features[batch], labels[batch])
                loss.backward()
                optimizer.step()
                last_phase_losses.append(float(loss.detach()))
    updated = {name: value.detach() for name, value in parameters.items()}
    return updated, float(np.mean(last_phase_losses))


def aggregate(
    global_parameters: dict[str, torch.Tensor],
    local_parameters: list[dict[str, torch.Tensor]],
    decoded: np.ndarray,
    groups: tuple[str, ...],
) -> dict[str, torch.Tensor]:
    """Average each group over the devices that delivered it (Eq. 21).

    Parameters
    ----------
    global_parameters : dict of torch.Tensor
        Current global parameters.
    local_parameters : list of dict of torch.Tensor
        Locally updated parameters, one dict per device.
    decoded : numpy.ndarray
        Boolean ``(num_devices, num_groups)``; ``decoded[n, i]`` is ``c_{n,i}``.
    groups : tuple of str
        Group names in message order.

    Returns
    -------
    dict of torch.Tensor
        New global parameters. A group with no reception keeps its value.
    """
    new_global = {}
    for group_index, name in enumerate(groups):
        senders = np.flatnonzero(decoded[:, group_index])
        if senders.size == 0:
            new_global[name] = global_parameters[name].clone()
        else:
            new_global[name] = torch.stack(
                [local_parameters[n][name] for n in senders]
            ).mean(dim=0)
    return new_global


@torch.no_grad()
def evaluate(
    model,
    parameters: dict[str, torch.Tensor],
    features: torch.Tensor,
    labels: torch.Tensor,
) -> dict[str, float]:
    """Return accuracy and mean cross-entropy of the full model on one split."""
    correct, loss_sum = 0, 0.0
    for start in range(0, features.shape[0], _EVAL_CHUNK):
        logits = model.logits(parameters, features[start : start + _EVAL_CHUNK])
        target = labels[start : start + _EVAL_CHUNK]
        correct += int((logits.argmax(dim=1) == target).sum())
        loss_sum += float(
            torch.nn.functional.cross_entropy(logits, target, reduction="sum")
        )
    count = features.shape[0]
    return {"accuracy": correct / count, "loss": loss_sum / count}


def _evaluate_mean(model, parameter_sets, features, labels) -> dict[str, float]:
    results = [evaluate(model, params, features, labels) for params in parameter_sets]
    return {
        key: float(np.mean([r[key] for r in results])) for key in ("accuracy", "loss")
    }


def train_federated(
    cfg: dict, data, model, seed: int, device: torch.device, dtype: torch.dtype
) -> dict:
    """Train one federated (or standalone) run and return its history.

    Parameters
    ----------
    cfg : dict
        Resolved configuration.
    data : FederatedMiniMnist
        Device, validation and test tensors.
    model : SlimmableQNN, SlimmableMLP or LinearSoftmax
        Model definition.
    seed : int
        Seed for initialisation, mini-batch order and fading.
    device : torch.device
        Device for tensors and parameters.
    dtype : torch.dtype
        Real dtype for features and parameters.

    Returns
    -------
    dict
        ``history`` (per-round metrics), ``decode_rates``, ``channel_summary``
        and ``final_parameters``.
    """
    training_cfg = cfg["training"]
    federated_cfg = cfg["federated"]
    scheme = federated_cfg["scheme"]
    rounds = training_cfg["rounds"]
    eval_every = federated_cfg["eval_every"]
    if training_cfg["optimizer"] != "adam":
        raise ValueError("Only the paper's Adam optimizer is implemented")
    phases = training_phases(training_cfg["local_training"], model)
    groups = tuple(model.groups)

    init_generator = torch.Generator().manual_seed(seed)
    shuffle_generator = torch.Generator().manual_seed(
        seed * 1_000_003 + _SHUFFLE_STREAM
    )
    global_parameters = {
        k: v.to(device) for k, v in model.init_parameters(init_generator).items()
    }

    def to_device(pair):
        return pair[0].to(device=device, dtype=dtype), pair[1].to(device)

    devices = [to_device(pair) for pair in data.devices]
    validation, test = to_device(data.validation), to_device(data.test)
    num_devices = len(devices)

    if scheme == "standalone":
        channel = None
        device_parameters = [
            {k: v.clone() for k, v in global_parameters.items()}
            for _ in range(num_devices)
        ]
        channel_summary = {"kind": "none", "scheme": "standalone"}
    else:
        channel = UplinkChannel(
            cfg["channel"], scheme, len(groups), num_devices, rounds, seed
        )
        channel_summary = channel.summary

    history = {
        "round": [],
        "train_loss": [],
        "validation_accuracy": [],
        "validation_loss": [],
        "test_accuracy": [],
        "test_loss": [],
        "decoded_per_group": [],
    }
    decoded_totals = np.zeros(len(groups))
    logger.info(
        "TRAINING_STARTED | rounds=%d | devices=%d | phases=%s | local_epochs=%d | batch=%d | lr=%g | "
        "parameter_counts=%s",
        rounds,
        num_devices,
        phases,
        training_cfg["local_epochs"],
        cfg["dataset"]["batch_size"],
        training_cfg["lr"],
        model.group_sizes(),
    )
    for round_index in range(rounds):
        learning_rate = learning_rate_at_round(
            training_cfg["lr"], training_cfg["lr_decay"], round_index
        )
        starts = (
            device_parameters
            if scheme == "standalone"
            else [global_parameters] * num_devices
        )
        local_results = [
            local_update(
                model,
                starts[n],
                devices[n][0],
                devices[n][1],
                phases,
                training_cfg["local_epochs"],
                cfg["dataset"]["batch_size"],
                learning_rate,
                shuffle_generator,
            )
            for n in range(num_devices)
        ]
        local_parameters = [params for params, _ in local_results]
        train_loss = float(np.mean([loss for _, loss in local_results]))
        if scheme == "standalone":
            device_parameters = local_parameters
            decoded_counts = [0] * len(groups)
        else:
            decoded = channel.decoded(round_index)
            global_parameters = aggregate(
                global_parameters, local_parameters, decoded, groups
            )
            decoded_counts = decoded.sum(axis=0).astype(int).tolist()
            decoded_totals += decoded.sum(axis=0)
        logger.info(
            "TRAIN_ROUND_COMPLETED | round=%d/%d | train_loss=%.6f | lr=%.6g | decoded_per_group=%s",
            round_index + 1,
            rounds,
            train_loss,
            learning_rate,
            dict(zip(groups, decoded_counts)),
        )
        is_last = round_index == rounds - 1
        if (round_index + 1) % eval_every == 0 or is_last:
            evaluated_sets = (
                device_parameters if scheme == "standalone" else [global_parameters]
            )
            validation_metrics = _evaluate_mean(model, evaluated_sets, *validation)
            test_metrics = _evaluate_mean(model, evaluated_sets, *test)
            history["round"].append(round_index + 1)
            history["train_loss"].append(train_loss)
            history["validation_accuracy"].append(validation_metrics["accuracy"])
            history["validation_loss"].append(validation_metrics["loss"])
            history["test_accuracy"].append(test_metrics["accuracy"])
            history["test_loss"].append(test_metrics["loss"])
            history["decoded_per_group"].append(decoded_counts)
            for split, metrics in (
                ("validation", validation_metrics),
                ("test", test_metrics),
            ):
                logger.info(
                    "EVALUATION_COMPLETED | split=%s | round=%d | accuracy=%.6f | loss=%.6f",
                    split,
                    round_index + 1,
                    metrics["accuracy"],
                    metrics["loss"],
                )

    decode_rates = {
        name: (
            None
            if channel is None
            else float(decoded_totals[i] / (rounds * num_devices))
        )
        for i, name in enumerate(groups)
    }
    final = (
        {"devices": [{k: v.cpu() for k, v in p.items()} for p in device_parameters]}
        if scheme == "standalone"
        else {k: v.cpu() for k, v in global_parameters.items()}
    )
    return {
        "history": history,
        "decode_rates": decode_rates,
        "channel_summary": channel_summary,
        "final_parameters": final,
    }
