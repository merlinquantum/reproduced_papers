"""Classical baselines on the raw normalised features.

Paper baselines (reference ``bsnn_simulation.ipynb``, Table I):

- ``SVC(kernel='linear' | 'sigmoid', degree=3, coef0=1, gamma='scale')`` with the
  default ``C = 1`` (multiclass handled by ``SVC`` itself, one-vs-one);
- the "Neural Network" / "CNN" baseline: ``PaperNNClassifier`` with hidden width
  ``d = 2 N_TBU``, cross-entropy on sigmoid outputs, Adam lr 1e-3, full batch,
  50 steps; test accuracy after the last step.

Fair baselines (Fair Baseline Plan, fixed before any result):

- B1: linear, sigmoid and RBF SVMs tuned by stratified 5-fold CV on the training
  split, one-vs-rest for multiclass (as the quantum SVM);
- B2: ``MLPClassifier`` (same widths, logits) trained with minibatch Adam, a
  learning-rate grid and early stopping on a validation split carved from the
  training split.
"""

from __future__ import annotations

import copy
import logging
from collections.abc import Sequence

import numpy as np
import torch
from sklearn.metrics import accuracy_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.multiclass import OneVsRestClassifier
from sklearn.svm import SVC
from torch import nn

from .data import SplitData
from .models import MLPClassifier, PaperNNClassifier, count_parameters
from .training import seed_like_reference

logger = logging.getLogger(__name__)


def _class_indices(labels: torch.Tensor) -> torch.Tensor:
    # Reference: Ionosphere labels -1/+1 become (y + 1) // 2; others are already 0..C-1.
    if int(labels.min()) < 0:
        return (labels + 1) // 2
    return labels


def paper_svm(data: SplitData, kernel: str) -> dict:
    """Paper SVM baseline with the reference settings."""
    classifier = SVC(kernel=kernel, degree=3, coef0=1, gamma="scale")
    classifier.fit(data.x_train.numpy(), data.y_train.numpy())
    accuracy = accuracy_score(
        data.y_test.numpy(), classifier.predict(data.x_test.numpy())
    )
    return {"test_accuracy": float(accuracy)}


def tuned_svm(
    data: SplitData, kernel: str, grid: dict, seed: int, folds: int = 5
) -> dict:
    """Baseline B1: hyperparameters chosen by CV on the training split only."""
    multiclass = data.n_classes > 2
    estimator = SVC(kernel=kernel)
    prefix = "estimator__" if multiclass else ""
    if multiclass:
        estimator = OneVsRestClassifier(estimator)
    param_grid = {f"{prefix}{name}": list(values) for name, values in grid.items()}
    search = GridSearchCV(
        estimator,
        param_grid,
        cv=StratifiedKFold(folds, shuffle=True, random_state=seed),
        scoring="accuracy",
        n_jobs=-1,
    )
    search.fit(data.x_train.numpy(), data.y_train.numpy())
    accuracy = accuracy_score(data.y_test.numpy(), search.predict(data.x_test.numpy()))
    selected = {
        key.removeprefix(prefix): value for key, value in search.best_params_.items()
    }
    return {
        "test_accuracy": float(accuracy),
        "cv_accuracy": float(search.best_score_),
        "selected": {
            key: (value if isinstance(value, str) else float(value))
            for key, value in selected.items()
        },
        "n_candidates": len(search.cv_results_["params"]),
    }


def paper_nn(
    data: SplitData,
    hidden_dim: int,
    *,
    epochs: int,
    lr: float,
    seed: int,
    device: torch.device,
    dtype: torch.dtype,
) -> dict:
    """Paper NN baseline: full batch, ``epochs`` Adam steps, sigmoid outputs into cross-entropy."""
    seed_like_reference(seed)
    model = PaperNNClassifier(data.n_features, hidden_dim, data.n_classes).to(
        device, dtype
    )
    x_train = data.x_train.to(device=device, dtype=dtype)
    x_test = data.x_test.to(device=device, dtype=dtype)
    y_train = _class_indices(data.y_train).to(device)
    y_test = _class_indices(data.y_test).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        loss = criterion(model(x_train), y_train)
        loss.backward()
        optimizer.step()
        model.eval()
        with torch.no_grad():
            test_accuracy = float((model(x_test).argmax(1) == y_test).float().mean())
        history.append(
            {
                "epoch": epoch,
                "loss": float(loss.detach()),
                "test_accuracy": test_accuracy,
            }
        )
        logger.debug(
            "paper_nn epoch=%d loss=%.6f test_acc=%.4f",
            epoch,
            history[-1]["loss"],
            test_accuracy,
        )
    return {
        "test_accuracy": history[-1]["test_accuracy"],
        "trainable_params": count_parameters(model),
        "history": history,
    }


def tuned_nn(
    data: SplitData,
    hidden_dim: int,
    *,
    lr_grid: Sequence[float],
    max_epochs: int,
    patience: int,
    batch_size: int,
    validation_fraction: float,
    seed: int,
    device: torch.device,
    dtype: torch.dtype,
) -> dict:
    """Baseline B2: properly trained NN of the paper's architecture.

    For each learning rate, train with minibatch Adam and keep the epoch with the
    best validation accuracy (early stopping with ``patience``); the learning
    rate with the best validation accuracy is reported on the test split.
    """
    labels = _class_indices(data.y_train).numpy()
    fit_idx, val_idx = train_test_split(
        np.arange(len(labels)),
        test_size=validation_fraction,
        random_state=seed,
        stratify=labels,
    )
    x_all = data.x_train.to(device=device, dtype=dtype)
    y_all = torch.as_tensor(labels, device=device)
    x_fit, y_fit = x_all[fit_idx], y_all[fit_idx]
    x_val, y_val = x_all[val_idx], y_all[val_idx]
    x_test = data.x_test.to(device=device, dtype=dtype)
    y_test = _class_indices(data.y_test).to(device)
    criterion = nn.CrossEntropyLoss()
    candidates = []
    for lr in lr_grid:
        seed_like_reference(seed)
        model = MLPClassifier(data.n_features, hidden_dim, data.n_classes).to(
            device, dtype
        )
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        generator = torch.Generator().manual_seed(seed)
        best = {"val_accuracy": -1.0, "epoch": 0, "state": None}
        for epoch in range(1, max_epochs + 1):
            model.train()
            order = torch.randperm(len(fit_idx), generator=generator).to(device)
            for start in range(0, len(order), batch_size):
                batch = order[start : start + batch_size]
                optimizer.zero_grad()
                criterion(model(x_fit[batch]), y_fit[batch]).backward()
                optimizer.step()
            model.eval()
            with torch.no_grad():
                val_accuracy = float((model(x_val).argmax(1) == y_val).float().mean())
            if val_accuracy > best["val_accuracy"]:
                best = {
                    "val_accuracy": val_accuracy,
                    "epoch": epoch,
                    "state": copy.deepcopy(model.state_dict()),
                }
            elif epoch - best["epoch"] >= patience:
                break
        model.load_state_dict(best["state"])
        model.eval()
        with torch.no_grad():
            test_accuracy = float((model(x_test).argmax(1) == y_test).float().mean())
        candidates.append(
            {
                "lr": float(lr),
                "val_accuracy": best["val_accuracy"],
                "best_epoch": best["epoch"],
                "test_accuracy": test_accuracy,
            }
        )
        logger.info(
            "TUNED_NN_CANDIDATE | lr=%g | best_epoch=%d | val_accuracy=%.4f",
            lr,
            best["epoch"],
            best["val_accuracy"],
        )
    selected = max(candidates, key=lambda item: item["val_accuracy"])
    return {
        "test_accuracy": selected["test_accuracy"],
        "selected_lr": selected["lr"],
        "val_accuracy": selected["val_accuracy"],
        "trainable_params": count_parameters(model),
        "candidates": candidates,
    }


__all__ = ["paper_nn", "paper_svm", "tuned_nn", "tuned_svm"]
