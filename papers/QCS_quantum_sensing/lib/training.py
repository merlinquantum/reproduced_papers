"""Training and model selection for the qubit-sensor experiments.

Follows the authors' ``clusterTrainMQQSP.py`` / ``trainMQQSPPar``:

* ``num_models`` independent restarts with angles drawn uniformly in ``[0, 2 pi)``;
* each restart is trained for ``num_rounds`` rounds of ``epochs_per_round`` epochs
  with a fresh Adam optimizer (lr ``1e-2``, batch 50, cross-entropy). At the start
  of every round after the first, the quantum angles are kept and the MLP
  post-processor is re-initialized, as in the authors' warm-started retraining
  (``rt1, rt2, ...``) where a new model is built and only ``theta``/``zeta`` are
  copied;
* training uses the same shot number ``S`` as inference.

Every (restart, round) pair is a candidate. The authors report the mean and
standard deviation of the test accuracy of the ``top_k = 5`` candidates ranked by
**test** accuracy (``QCSA_Qubits_Static_Zenodo.ipynb``, cell 29). This module
reports that number under ``selection_on_test_authors`` and, as the primary
leakage-free result, the same statistic for the ``top_k`` candidates ranked by
accuracy on the separately generated validation split.
"""

from __future__ import annotations

import copy
import logging

import numpy as np
import torch
from torch import nn

from .qubit_sensors import QSPSensor

logger = logging.getLogger(__name__)


@torch.no_grad()
def accuracy(
    model: QSPSensor, inputs: torch.Tensor, labels: torch.Tensor, batch_size: int = 4096
) -> float:
    """Finite-shot classification accuracy (one sampled readout per input)."""
    model.eval()
    correct = 0
    for start in range(0, inputs.shape[0], batch_size):
        logits = model(inputs[start : start + batch_size])
        correct += (
            (logits.argmax(dim=1) == labels[start : start + batch_size]).sum().item()
        )
    return correct / inputs.shape[0]


def _reset_post_processor(model: QSPSensor) -> None:
    for layer in model.post_processor:
        if isinstance(layer, nn.Linear):
            layer.reset_parameters()


def train_one_round(
    model: QSPSensor,
    train_loader: torch.utils.data.DataLoader,
    epochs: int,
    lr: float,
    progress_label: str,
) -> list[float]:
    """Train ``model`` for ``epochs`` epochs with a fresh Adam optimizer.

    Returns
    -------
    list of float
        Mean training cross-entropy of each epoch.
    """
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    epoch_losses = []
    for epoch in range(1, epochs + 1):
        model.train()
        total, count = 0.0, 0
        for inputs, labels in train_loader:
            optimizer.zero_grad()
            loss = loss_fn(model(inputs), labels)
            loss.backward()
            optimizer.step()
            total += loss.item() * inputs.shape[0]
            count += inputs.shape[0]
        epoch_losses.append(total / count)
        logger.info(
            "TRAIN_EPOCH_COMPLETED | %s | epoch=%d/%d | loss=%.6f | lr=%.3g",
            progress_label,
            epoch,
            epochs,
            epoch_losses[-1],
            lr,
        )
    return epoch_losses


def select_top_k(candidates: list[dict], key: str, top_k: int) -> dict:
    """Summarize the test accuracy of the ``top_k`` candidates ranked by ``key``.

    Ties are broken by candidate order (restart, then round), which does not
    depend on the test split.
    """
    order = sorted(range(len(candidates)), key=lambda i: -candidates[i][key])[:top_k]
    test_accuracies = np.array([candidates[i]["test_accuracy"] for i in order])
    return {
        "ranked_by": key,
        "top_k": len(order),
        "candidate_indices": order,
        "test_accuracy_mean": float(test_accuracies.mean()),
        "test_accuracy_std": float(test_accuracies.std()),
        "test_error_percent_mean": float(100 * (1 - test_accuracies.mean())),
        "test_error_percent_std": float(100 * test_accuracies.std()),
    }


def train_candidates(
    build_model,
    train_loader: torch.utils.data.DataLoader,
    eval_splits: dict[str, tuple[torch.Tensor, torch.Tensor]],
    training_cfg: dict,
) -> tuple[list[dict], list[dict]]:
    """Train all restarts and rounds and evaluate every candidate.

    Parameters
    ----------
    build_model : callable
        ``build_model(restart_index) -> QSPSensor`` returning a freshly initialized model.
    train_loader : torch.utils.data.DataLoader
        Training batches.
    eval_splits : dict
        ``{"train": (x, y), "validation": (x, y), "test": (x, y)}`` tensors.
    training_cfg : dict
        Keys ``num_models``, ``num_rounds``, ``epochs_per_round``, ``lr`` and
        ``reinit_post_processor_each_round``.

    Returns
    -------
    tuple of (list of dict, list of dict)
        Candidate records (accuracies, losses) and the matching ``state_dict`` copies.
    """
    num_models = int(training_cfg["num_models"])
    num_rounds = int(training_cfg["num_rounds"])
    epochs = int(training_cfg["epochs_per_round"])
    lr = float(training_cfg["lr"])
    reinit = bool(training_cfg["reinit_post_processor_each_round"])

    candidates, states = [], []
    for restart in range(num_models):
        model = build_model(restart)
        for round_index in range(num_rounds):
            if round_index > 0 and reinit:
                _reset_post_processor(model)
            label = f"restart={restart + 1}/{num_models} | round={round_index + 1}/{num_rounds}"
            losses = train_one_round(model, train_loader, epochs, lr, label)
            record = {
                "restart": restart,
                "round": round_index,
                "final_train_loss": losses[-1],
            }
            for split, (x, y) in eval_splits.items():
                logger.info("EVALUATION_STARTED | split=%s | %s", split, label)
                record[f"{split}_accuracy"] = accuracy(model, x, y)
                logger.info(
                    "EVALUATION_COMPLETED | split=%s | %s | accuracy=%.6f",
                    split,
                    label,
                    record[f"{split}_accuracy"],
                )
            candidates.append(record)
            states.append(copy.deepcopy(model.state_dict()))
    return candidates, states
