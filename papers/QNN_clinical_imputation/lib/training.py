"""Training of the imputation regressors (joint and layer-wise, paper Sec. II B).

The paper states no optimizer, learning rate or epoch budget. Every network
uses Adam, the same learning-rate candidates and the same total number of
epochs; the learning rate is selected on a validation part of the training
split (see README.md, "Reproduction Scope").
"""

from __future__ import annotations

import copy
import logging
import math

import torch
from torch import nn

from .models import ButterflyQNNLayer, ImputationRegressor, build_regressor

logger = logging.getLogger(__name__)

STRATEGIES = ("joint", "layerwise")


def _epoch_batches(n_rows: int, batch_size: int, generator: torch.Generator):
    """Yield shuffled index batches for one epoch."""
    order = torch.randperm(n_rows, generator=generator)
    for start in range(0, n_rows, batch_size):
        yield order[start : start + batch_size]


def _mean_squared_error(
    model: nn.Module, features: torch.Tensor, targets: torch.Tensor
) -> float:
    """Evaluate the mean squared error in evaluation mode."""
    model.eval()
    with torch.no_grad():
        return float(nn.functional.mse_loss(model(features), targets))


def _run_epochs(
    model: ImputationRegressor,
    parameters: list[nn.Parameter],
    tensors: dict[str, torch.Tensor],
    learning_rate: float,
    epochs: int,
    batch_size: int,
    generator: torch.Generator,
    label: str,
    history: list[dict],
) -> None:
    """Optimise ``parameters`` with Adam and append one record per epoch."""
    optimizer = torch.optim.Adam(parameters, lr=learning_rate)
    n_rows = tensors["train_x"].shape[0]
    for epoch in range(1, epochs + 1):
        model.train()
        squared_error_sum = 0.0
        for batch in _epoch_batches(n_rows, batch_size, generator):
            batch = batch.to(tensors["train_x"].device)
            optimizer.zero_grad()
            loss = nn.functional.mse_loss(
                model(tensors["train_x"][batch]), tensors["train_y"][batch]
            )
            loss.backward()
            optimizer.step()
            squared_error_sum += float(loss.detach()) * batch.shape[0]
            logger.debug(
                "TRAIN_BATCH_COMPLETED | %s | loss=%.6f", label, float(loss.detach())
            )
        record = {
            "stage": label,
            "epoch": epoch,
            "train_mse": squared_error_sum / n_rows,
            "validation_mse": _mean_squared_error(
                model, tensors["validation_x"], tensors["validation_y"]
            ),
        }
        history.append(record)
        logger.info(
            "TRAIN_EPOCH_COMPLETED | %s | epoch=%d/%d | lr=%.6g | train_mse=%.6f | validation_mse=%.6f",
            label,
            epoch,
            epochs,
            learning_rate,
            record["train_mse"],
            record["validation_mse"],
        )


def _fit_once(
    n_features: int,
    model_cfg: dict,
    training_cfg: dict,
    tensors: dict[str, torch.Tensor],
    learning_rate: float,
    seed: int,
    label: str,
) -> tuple[ImputationRegressor, list[dict]]:
    """Train one network with one learning rate."""
    strategy = training_cfg["strategy"]
    if strategy not in STRATEGIES:
        raise ValueError(
            f"training.strategy must be one of {STRATEGIES}, got {strategy!r}"
        )
    is_quantum = model_cfg["central"] == "butterfly_qnn"
    if strategy == "layerwise" and not is_quantum:
        raise ValueError(
            "layer-wise training is defined for the butterfly_qnn central layer"
        )

    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    model_cfg = copy.deepcopy(model_cfg)
    hardware_options = {}
    if is_quantum:
        n_layers = int(math.log2(model_cfg["central_width"]))
        qnn_cfg = model_cfg["qnn"]
        qnn_cfg["n_active_layers"] = (
            n_layers - 1 if strategy == "layerwise" else n_layers
        )
        if strategy == "layerwise":
            # Shots and noise model the hardware stage only (stage 2); the
            # n/2-qubit circuits of stage 1 are trained in ideal simulation.
            hardware_options = {
                "shots": qnn_cfg["shots"],
                "depolarizing_probability": qnn_cfg["depolarizing_probability"],
            }
            qnn_cfg["shots"], qnn_cfg["depolarizing_probability"] = None, 0.0
    model = build_regressor(n_features, model_cfg)
    model.to(tensors["train_x"].device, tensors["train_x"].dtype)

    history: list[dict] = []
    batch_size = training_cfg["batch_size"]
    if strategy == "joint":
        _run_epochs(
            model,
            list(model.parameters()),
            tensors,
            learning_rate,
            training_cfg["epochs"],
            batch_size,
            generator,
            f"{label} stage=joint",
            history,
        )
        return model, history

    stage1_epochs = training_cfg["stage1_epochs"]
    stage2_epochs = training_cfg["epochs"] - stage1_epochs
    if not 0 < stage1_epochs < training_cfg["epochs"]:
        raise ValueError("training.stage1_epochs must be in (0, training.epochs)")
    # Stage 1 (paper Fig. 2): two independent n/2-qubit Butterfly circuits.
    _run_epochs(
        model,
        list(model.parameters()),
        tensors,
        learning_rate,
        stage1_epochs,
        batch_size,
        generator,
        f"{label} stage=subcircuits",
        history,
    )
    # Stage 2: freeze the trained gates, add the coupling layer and train it
    # with the parallel shift. The encoder is frozen because its gradient
    # would need shifts of the RY data-loading angles, which Table I does not
    # count. The classical head needs only d(loss)/d(<Z_i>) and stays trainable.
    qnn_layer = model.central
    assert isinstance(qnn_layer, ButterflyQNNLayer)
    for parameter in list(model.encoder.parameters()) + list(qnn_layer.parameters()):
        parameter.requires_grad_(False)
    qnn_layer.add_layer(identity=True)
    qnn_layer.shots = hardware_options["shots"]
    qnn_layer.depolarizing_probability = hardware_options["depolarizing_probability"]
    qnn_layer.gradient_method = training_cfg["stage2_gradient"]
    qnn_layer.seed_sampling(seed)
    qnn_layer.circuit_evaluations = 0
    trainable = [qnn_layer.layer_angles[-1], *model.head.parameters()]
    _run_epochs(
        model,
        trainable,
        tensors,
        learning_rate,
        stage2_epochs,
        batch_size,
        generator,
        f"{label} stage=coupling_layer",
        history,
    )
    return model, history


def fit_regressor(
    n_features: int,
    model_cfg: dict,
    training_cfg: dict,
    tensors: dict[str, torch.Tensor],
    seed: int,
    label: str,
) -> tuple[ImputationRegressor, dict]:
    """Train one network per learning-rate candidate and keep the best.

    Parameters
    ----------
    n_features : int
        Number of input features.
    model_cfg : dict
        ``model`` block of the method config.
    training_cfg : dict
        Keys ``strategy``, ``epochs``, ``batch_size``, ``learning_rates`` and,
        for ``"layerwise"``, ``stage1_epochs`` and ``stage2_gradient``.
    tensors : dict[str, torch.Tensor]
        ``train_x``, ``train_y``, ``validation_x``, ``validation_y``, all
        standardised.
    seed : int
        Seed of the initialisation and of the batch order.
    label : str
        Prefix of the log lines.

    Returns
    -------
    tuple[ImputationRegressor, dict]
        The selected model and a report with the selected learning rate, the
        final validation error of every candidate and the selected history.
    """
    candidates = training_cfg["learning_rates"]
    if not candidates:
        raise ValueError("training.learning_rates must list at least one value")
    best: tuple[float, ImputationRegressor, list[dict], float] | None = None
    final_validation = {}
    for learning_rate in candidates:
        logger.info("MODEL_FIT_STARTED | %s | lr=%.6g", label, learning_rate)
        model, history = _fit_once(
            n_features, model_cfg, training_cfg, tensors, learning_rate, seed, label
        )
        # Selection rule: validation MSE after the last epoch, lower is better.
        validation_mse = _mean_squared_error(
            model, tensors["validation_x"], tensors["validation_y"]
        )
        final_validation[str(learning_rate)] = validation_mse
        if best is None or validation_mse < best[0]:
            best = (validation_mse, model, history, learning_rate)
    assert best is not None
    central = best[1].central
    report = {
        "selected_learning_rate": best[3],
        "final_validation_mse": final_validation,
        "history": best[2],
        "central_parameters": best[1].central_parameter_count(),
        "stage2_circuit_evaluations": (
            central.circuit_evaluations
            if isinstance(central, ButterflyQNNLayer)
            else None
        ),
    }
    return best[1], report
