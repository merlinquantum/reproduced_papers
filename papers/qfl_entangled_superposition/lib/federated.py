"""eSQFL training loop: local training (Alg. 1) and server aggregation (Alg. 2)."""

from __future__ import annotations

import logging

import numpy as np
import torch

from . import channel
from .data import FederatedMnist
from .model import SlimmableQNN, evaluate_depths, local_loss

logger = logging.getLogger(__name__)

AGGREGATION_RULES = ("all_depths_nonempty", "per_depth")


def learning_rate_at_round(base_lr: float, decay: float, round_index: int) -> float:
    """Return ``eta_t = eta_1 / (1 + decay * t)`` for 0-based round ``t``.

    Table I lists a "decaying rate" of 0.001 without a schedule; this
    inverse-time schedule is our assumption.
    """
    return base_lr / (1.0 + decay * round_index)


def local_update(
    model: SlimmableQNN,
    global_parameters: torch.Tensor,
    images: torch.Tensor,
    labels: torch.Tensor,
    training_cfg: dict,
    batch_size: int,
    learning_rate: float,
    generator: torch.Generator,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Run ``E`` local SGD iterations and return the accumulated gradient.

    Implements Algorithm 1 and Eq. 13: the device updates its local copy with
    ``theta <- theta - eta * grad`` at every iteration and transmits the sum of
    the gradients ``g = sum_e grad_e`` (the paper's text and equation leave the
    learning rate out of ``g``).

    Parameters
    ----------
    model : SlimmableQNN
        Model definition.
    global_parameters : torch.Tensor
        Broadcast global parameters ``Theta_t``, shape ``(L, 4, 3)``.
    images, labels : torch.Tensor
        The device's local data (128 samples).
    training_cfg : dict
        ``training`` section: ``local_iterations``, ``balance_lambda``,
        ``distillation``, ``teacher_detached``, ``loss_depths``, ``lambda_on``.
    batch_size : int
        Mini-batch size ``D``.
    learning_rate : float
        ``eta_t`` for this round.
    generator : torch.Generator
        Source of the batch order.

    Returns
    -------
    tuple
        Accumulated gradient of shape ``(L, 4, 3)`` and averaged loss diagnostics.
    """
    parameters = global_parameters.clone().requires_grad_(True)
    accumulated = torch.zeros_like(global_parameters)
    sample_count = labels.shape[0]
    order = torch.randperm(sample_count, generator=generator)
    cursor = 0
    diagnostics_sum: dict[str, float] = {}
    iterations = training_cfg["local_iterations"]
    for _ in range(iterations):
        if cursor + batch_size > sample_count:
            order = torch.randperm(sample_count, generator=generator)
            cursor = 0
        index = order[cursor : cursor + batch_size]
        cursor += batch_size
        loss, diagnostics = local_loss(
            model,
            parameters,
            images[index],
            labels[index],
            training_cfg["balance_lambda"],
            training_cfg["distillation"],
            training_cfg["teacher_detached"],
            full_depth_only=training_cfg["loss_depths"] == "full_only",
            lambda_on=training_cfg["lambda_on"],
        )
        (gradient,) = torch.autograd.grad(loss, parameters)
        accumulated += gradient
        with torch.no_grad():
            parameters -= learning_rate * gradient
        diagnostics["loss"] = float(loss.detach())
        for key, value in diagnostics.items():
            diagnostics_sum[key] = diagnostics_sum.get(key, 0.0) + value
    return accumulated, {k: v / iterations for k, v in diagnostics_sum.items()}


def aggregate(
    global_parameters: torch.Tensor,
    gradients: torch.Tensor,
    decoded_depths: np.ndarray,
    learning_rate: float,
    rule: str,
) -> tuple[torch.Tensor, bool, list[int]]:
    """Server update of Eq. 20 / Algorithm 2.

    Layer ``l`` is updated with the mean gradient of the devices that decoded
    message ``l`` (set ``X_l``). The paper's prose says aggregation happens only
    if every ``X_l`` is non-empty; Algorithm 2 line 8 as printed says the
    opposite. We follow the prose (``"all_depths_nonempty"``) and offer
    ``"per_depth"`` (update each layer that received at least one gradient) as
    a documented variant.

    Parameters
    ----------
    global_parameters : torch.Tensor
        ``Theta_t`` of shape ``(L, 4, 3)``.
    gradients : torch.Tensor
        Per-device accumulated gradients, shape ``(K, L, 4, 3)``.
    decoded_depths : numpy.ndarray
        Number of messages decoded per device, shape ``(K,)``.
    learning_rate : float
        ``eta_t``.
    rule : str
        ``"all_depths_nonempty"`` or ``"per_depth"``.

    Returns
    -------
    tuple
        New parameters, whether an update was applied, and ``|X_l|`` per layer.

    Raises
    ------
    ValueError
        If ``rule`` is unknown.
    """
    if rule not in AGGREGATION_RULES:
        raise ValueError(f"Unknown aggregation rule '{rule}'; use {AGGREGATION_RULES}")
    num_layers = global_parameters.shape[0]
    set_sizes = [
        int((decoded_depths >= layer + 1).sum()) for layer in range(num_layers)
    ]
    if rule == "all_depths_nonempty" and min(set_sizes) == 0:
        return global_parameters, False, set_sizes
    updated = global_parameters.clone()
    applied = False
    for layer in range(num_layers):
        members = torch.from_numpy(decoded_depths >= layer + 1)
        if members.sum() == 0:
            continue
        updated[layer] -= learning_rate * gradients[members, layer].mean(dim=0)
        applied = True
    return updated, applied, set_sizes


def resolve_power_fractions(federated_cfg: dict, num_layers: int) -> np.ndarray | None:
    """Return ``nu`` for superposition coding, solving Eq. 31 when asked.

    Parameters
    ----------
    federated_cfg : dict
        ``federated`` section. ``power_allocation`` is ``"optimal"`` or an
        explicit list of ``L`` fractions summing to 1; unused by other schemes.
    num_layers : int
        ``L``.

    Returns
    -------
    numpy.ndarray | None
        ``nu`` or ``None`` when the scheme does not use superposition coding.

    Raises
    ------
    ValueError
        If the explicit allocation has the wrong length.
    """
    if federated_cfg["scheme"] != "superposition_coding":
        return None
    channel_cfg = federated_cfg["channel"]
    allocation = federated_cfg["power_allocation"]
    if allocation == "optimal":
        return channel.solve_power_allocation(
            num_layers,
            channel.db_to_linear(channel_cfg["avg_snr_db"]),
            channel_cfg["rate_threshold_sinr"],
        )
    nu = np.asarray(allocation, dtype=np.float64)
    if nu.shape != (num_layers,):
        raise ValueError(
            f"power_allocation must list {num_layers} fractions, got {allocation}"
        )
    return nu


def resolve_device(name: str) -> torch.device:
    """Return the torch device for ``cfg["device"]``.

    Parameters
    ----------
    name : str
        ``"cpu"`` or a CUDA device string such as ``"cuda:0"``.

    Returns
    -------
    torch.device
        The requested device.

    Raises
    ------
    ValueError
        For ``mps``: the simulator uses complex tensors, which MPS lacks.
    """
    device = torch.device(name)
    if device.type == "mps":
        raise ValueError(
            "The statevector simulator needs complex tensors; MPS does not support them"
        )
    return device


def train_federated(
    cfg: dict, data: FederatedMnist, model: SlimmableQNN, seed: int
) -> dict:
    """Train one federated run and return per-round histories.

    Channel fading draws use their own generator seeded from ``seed`` only, so
    runs with the same seed see identical fading regardless of model or scheme
    (paired comparisons).

    Parameters
    ----------
    cfg : dict
        Resolved configuration.
    data : FederatedMnist
        Device, validation and test tensors.
    model : SlimmableQNN
        Model definition.
    seed : int
        Run seed.

    Returns
    -------
    dict
        ``history`` (per-round lists), ``final_parameters`` and the channel
        description used (``power_fractions``, ``thresholds``,
        ``decoding_probabilities``).
    """
    training_cfg = cfg["training"]
    federated_cfg = cfg["federated"]
    channel_cfg = federated_cfg["channel"]
    init_generator = torch.Generator().manual_seed(seed)
    batch_generator = torch.Generator().manual_seed(seed + 1)
    fading_rng = np.random.default_rng(seed + 2)

    power_fractions = resolve_power_fractions(federated_cfg, model.num_layers)
    thresholds = channel.decode_thresholds(
        federated_cfg["scheme"],
        model.num_layers,
        channel.db_to_linear(channel_cfg["avg_snr_db"]),
        channel_cfg["rate_threshold_sinr"],
        power_fractions,
    )
    probabilities = channel.decoding_probabilities(thresholds)
    logger.info(
        "CHANNEL_READY | scheme=%s | nu=%s | decoding_probabilities=%s",
        federated_cfg["scheme"],
        None if power_fractions is None else np.round(power_fractions, 4).tolist(),
        np.round(probabilities, 4).tolist(),
    )

    device = resolve_device(cfg["device"])
    # Generators stay on the CPU so runs are identical across devices; tensors move.
    parameters = model.initial_parameters(init_generator).to(device)
    devices_data = [(x.to(device), y.to(device)) for x, y in data.devices]
    validation_data = tuple(t.to(device) for t in data.validation)
    test_data = tuple(t.to(device) for t in data.test)
    rounds = training_cfg["rounds"]
    batch_size = cfg["dataset"]["batch_size"]
    history: dict[str, list] = {
        k: []
        for k in (
            "learning_rate",
            "aggregated",
            "set_sizes",
            "train_loss",
            "validation",
            "test",
        )
    }
    logger.info("TRAINING_STARTED | rounds=%d | devices=%d", rounds, len(data.devices))
    for round_index in range(rounds):
        learning_rate = learning_rate_at_round(
            training_cfg["lr"], training_cfg["lr_decay"], round_index
        )
        decoded = channel.sample_decoded_depths(
            thresholds, len(data.devices), fading_rng
        )
        device_gradients, losses = [], []
        for images, labels in devices_data:
            gradient, diagnostics = local_update(
                model,
                parameters,
                images,
                labels,
                training_cfg,
                batch_size,
                learning_rate,
                batch_generator,
            )
            device_gradients.append(gradient)
            losses.append(diagnostics["loss"])
        parameters, applied, set_sizes = aggregate(
            parameters,
            torch.stack(device_gradients),
            decoded,
            learning_rate,
            federated_cfg["aggregation_rule"],
        )
        validation = evaluate_depths(model, parameters, *validation_data)
        test = evaluate_depths(model, parameters, *test_data)
        history["learning_rate"].append(learning_rate)
        history["aggregated"].append(applied)
        history["set_sizes"].append(set_sizes)
        history["train_loss"].append(float(np.mean(losses)))
        history["validation"].append(validation)
        history["test"].append(test)
        logger.info(
            "TRAIN_EPOCH_COMPLETED | epoch=%d/%d | loss=%.6f | lr=%.6g | aggregated=%s | set_sizes=%s",
            round_index + 1,
            rounds,
            history["train_loss"][-1],
            learning_rate,
            applied,
            set_sizes,
        )
        logger.info(
            "EVALUATION_COMPLETED | split=validation | epoch=%d | accuracy=%s",
            round_index + 1,
            np.round(validation["accuracy"], 4).tolist(),
        )
        logger.info(
            "EVALUATION_COMPLETED | split=test | epoch=%d | accuracy=%s",
            round_index + 1,
            np.round(test["accuracy"], 4).tolist(),
        )
    return {
        "history": history,
        "final_parameters": parameters,
        "power_fractions": None
        if power_fractions is None
        else power_fractions.tolist(),
        "thresholds": thresholds.tolist(),
        "decoding_probabilities": probabilities.tolist(),
    }
