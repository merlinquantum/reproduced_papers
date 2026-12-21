"""Federated training loop for the FQNGD reproduction (Algorithm 1, Eq. 11).

Each global step, every client computes a gradient of its local cross-entropy at
the shared parameters and uploads one gradient-sized vector; the server forms the
``N_k / N`` weighted sum and updates the global parameters.

* ``fqngd``: clients upload ``g_k^+ grad L_k`` (block-diagonal natural gradient);
  the server takes the plain step of Eq. 11.
* ``sgd``, ``adagrad``, ``adam``: clients upload the raw gradient; the server
  feeds the aggregate to the named optimizer. The paper does not say where the
  baselines keep their optimizer state, so the server holds it (FedOpt style).
"""

from __future__ import annotations

import logging
import time

import torch
import torch.nn.functional as F

from .data import TaskData
from .vqc import VQCSimulator

logger = logging.getLogger(__name__)

OPTIMIZERS = ("fqngd", "sgd", "adagrad", "adam")
_BYTES_PER_PARAMETER = 4  # float32 on the wire


def build_server_optimizer(name: str, parameter: torch.nn.Parameter, lr: float):
    """Server-side optimizer for the aggregated gradient.

    Parameters
    ----------
    name : str
        ``"fqngd"`` and ``"sgd"`` use plain gradient descent (FQNGD differs in
        what the clients upload), ``"adagrad"`` and ``"adam"`` use the torch
        implementations with default constants.
    parameter : torch.nn.Parameter
        Global VQC angles.
    lr : float
        Learning rate.

    Returns
    -------
    torch.optim.Optimizer
        Configured optimizer.

    Raises
    ------
    ValueError
        If ``name`` is not one of :data:`OPTIMIZERS`.
    """
    if name in ("fqngd", "sgd"):
        return torch.optim.SGD([parameter], lr=lr)
    if name == "adagrad":
        return torch.optim.Adagrad([parameter], lr=lr)
    if name == "adam":
        return torch.optim.Adam([parameter], lr=lr)
    raise ValueError(f"Unknown training.optimizer '{name}'; use one of {OPTIMIZERS}")


@torch.no_grad()
def evaluate(
    model: VQCSimulator,
    theta: torch.Tensor,
    features: torch.Tensor,
    labels: torch.Tensor,
    chunk: int = 4096,
) -> dict:
    """Mean cross-entropy and accuracy of the global model on one split.

    Parameters
    ----------
    model : VQCSimulator
        Simulator.
    theta : torch.Tensor
        Global angles.
    features, labels : torch.Tensor
        Split tensors.
    chunk : int
        Default value is 4096. Evaluation chunk size.

    Returns
    -------
    dict
        ``{"cost": float, "accuracy": float, "count": int}``; ``None`` cost and
        accuracy for an empty split.
    """
    count = int(labels.shape[0])
    if count == 0:
        return {"cost": None, "accuracy": None, "count": 0}
    total_loss, correct = 0.0, 0
    for start in range(0, count, chunk):
        logits, _ = model.forward(theta, features[start : start + chunk])
        target = labels[start : start + chunk].to(model.device)
        total_loss += float(F.cross_entropy(logits, target, reduction="sum"))
        correct += int((logits.argmax(dim=1) == target).sum())
    return {"cost": total_loss / count, "accuracy": correct / count, "count": count}


def _client_batch(task, client, step_generator, local_batch_size, device):
    rows = task.client_indices[client]
    if local_batch_size is not None and local_batch_size < rows.shape[0]:
        rows = rows[
            torch.randperm(rows.shape[0], generator=step_generator)[:local_batch_size]
        ]
    return task.features["train"][rows].to(device), task.labels["train"][rows].to(
        device
    )


def _steps_to_targets(cost_curve: list, targets: list) -> dict:
    result = {}
    for target in targets:
        reached = [step for step, cost in enumerate(cost_curve) if cost <= target]
        result[str(target)] = reached[0] if reached else None
    return result


def train_federated(cfg: dict, task: TaskData, model: VQCSimulator, seed: int) -> dict:
    """Train the global VQC with the configured optimizer and evaluate it.

    Parameters
    ----------
    cfg : dict
        Resolved configuration (``training``, ``federated``, ``model``,
        ``natural_gradient`` sections).
    task : TaskData
        Data and client partition.
    model : VQCSimulator
        Simulator.
    seed : int
        Seed for the initial angles and mini-batch sampling.

    Returns
    -------
    dict
        ``cost_curve`` (cost after ``t`` updates, ``steps + 1`` values),
        ``evaluations`` (list of per-split metrics at evaluation steps),
        ``final`` (final per-split metrics), ``steps_to_cost_target``,
        ``resources``, ``seconds`` and ``final_parameters``.

    Raises
    ------
    ValueError
        If the optimizer name is unknown.
    KeyError
        If a required config key is missing.
    """
    training = cfg["training"]
    optimizer_name = training["optimizer"]
    steps = int(training["steps"])
    eval_every = int(training["eval_every"])
    lr = float(training["lr"])
    local_batch_size = cfg["federated"]["local_batch_size"]
    natural = cfg["natural_gradient"]
    num_clients = len(task.client_indices)
    sizes = torch.tensor(
        [rows.shape[0] for rows in task.client_indices], dtype=model.real_dtype
    )
    client_weights = (sizes / sizes.sum()).tolist()

    init_generator = torch.Generator().manual_seed(seed)
    step_generator = torch.Generator().manual_seed(seed + 1)
    theta = torch.nn.Parameter(
        model.initial_parameters(
            cfg["model"]["init"], float(cfg["model"]["init_scale"]), init_generator
        )
    )
    optimizer = build_server_optimizer(optimizer_name, theta, lr)
    device = model.device
    split_data = {
        name: (task.features[name].to(device), task.labels[name].to(device))
        for name in ("train", "validation", "test")
    }

    def evaluate_all(step: int) -> dict:
        row = {"step": step}
        for name, (features, labels) in split_data.items():
            row[name] = evaluate(model, theta.detach(), features, labels)
        logger.info(
            "EVALUATION_COMPLETED | step=%d | train_cost=%.6f | train_accuracy=%.6f | test_accuracy=%.6f",
            step,
            row["train"]["cost"],
            row["train"]["accuracy"],
            row["test"]["accuracy"],
        )
        return row

    logger.info(
        "TRAINING_STARTED | optimizer=%s | lr=%g | steps=%d | clients=%d | parameters=%d",
        optimizer_name,
        lr,
        steps,
        num_clients,
        model.num_parameters,
    )
    started = time.perf_counter()
    evaluations = [evaluate_all(0)]
    cost_curve: list[float] = []
    for step in range(1, steps + 1):
        step_started = time.perf_counter()
        aggregate = torch.zeros_like(theta)
        step_cost = 0.0
        for client in range(num_clients):
            features, labels = _client_batch(
                task, client, step_generator, local_batch_size, device
            )
            local_theta = theta.detach().clone().requires_grad_(True)
            logits, states = model.forward(
                local_theta, features, record_states=(optimizer_name == "fqngd")
            )
            loss = F.cross_entropy(logits, labels)
            (gradient,) = torch.autograd.grad(loss, local_theta)
            if optimizer_name == "fqngd":
                blocks = model.metric_blocks(states, float(natural["metric_scale"]))
                gradient = model.natural_gradient(
                    gradient, blocks, float(natural["damping"])
                )
            aggregate += client_weights[client] * gradient
            step_cost += client_weights[client] * float(loss.detach())
        cost_curve.append(step_cost)
        theta.grad = aggregate
        optimizer.step()
        logger.info(
            "TRAIN_STEP_COMPLETED | step=%d/%d | cost=%.6f | upload_norm=%.4g | seconds=%.3f",
            step,
            steps,
            step_cost,
            float(aggregate.norm()),
            time.perf_counter() - step_started,
        )
        if step % eval_every == 0 and step != steps:
            evaluations.append(evaluate_all(step))
    final = evaluate_all(steps)
    evaluations.append(final)
    cost_curve.append(final["train"]["cost"])

    parameters = model.num_parameters
    is_circuit = getattr(model, "is_circuit_model", True)
    resources = {
        "parameters": parameters,
        "clients": num_clients,
        # Upload of one gradient-sized vector per client plus the broadcast of the
        # global parameters to every client, per round.
        "bytes_per_round": 2 * num_clients * parameters * _BYTES_PER_PARAMETER,
        # Hardware-equivalent circuit executions per client per step: a
        # parameter-shift gradient needs 2P; the metric needs one measurement
        # circuit per rotation family (3 per layer). The simulator uses autograd.
        "gradient_circuits_per_client_step": 2 * parameters if is_circuit else None,
        "metric_circuits_per_client_step": None
        if not is_circuit
        else (model.metric_circuits_per_step if optimizer_name == "fqngd" else 0),
    }
    return {
        "cost_curve": cost_curve,
        "evaluations": evaluations,
        "final": final,
        "steps_to_cost_target": _steps_to_targets(cost_curve, training["cost_targets"]),
        "resources": resources,
        "seconds": time.perf_counter() - started,
        "final_parameters": theta.detach().cpu(),
    }
