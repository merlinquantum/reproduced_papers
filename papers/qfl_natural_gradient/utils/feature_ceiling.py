"""Classical ceiling on the circuit's 8-feature input (gap diagnosis, not a paper experiment).

Fits a softmax regression and a small MLP on exactly the features the VQC sees
(``lib.data.build_task``) and reports train and test accuracy, to separate an
information bottleneck in the input reduction from a limit of the circuit.

Usage: ``python utils/feature_ceiling.py <repo_root_absolute_data_root>``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR.parent.parent))
sys.path.insert(0, str(PROJECT_DIR))

from lib.data import build_task  # noqa: E402


def fit(model: torch.nn.Module, x, y, steps: int = 2000) -> None:
    """Full-batch Adam fit of ``model`` with cross-entropy."""
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    for _ in range(steps):
        optimizer.zero_grad()
        torch.nn.functional.cross_entropy(model(x), y).backward()
        optimizer.step()


def main(config_path: Path) -> None:
    """Report classical train/test accuracy on the VQC input features for one config."""
    cfg = json.loads(config_path.read_text())
    task = build_task(cfg, seed=0)
    x_train, y_train = task.features["train"].float(), task.labels["train"]
    x_test, y_test = task.features["test"].float(), task.labels["test"]
    report = {}
    for name, hidden in (("softmax_regression", None), ("mlp_64", 64)):
        torch.manual_seed(0)
        classes = task.num_classes
        model = (
            torch.nn.Linear(x_train.shape[1], classes)
            if hidden is None
            else torch.nn.Sequential(
                torch.nn.Linear(x_train.shape[1], hidden),
                torch.nn.ReLU(),
                torch.nn.Linear(hidden, classes),
            )
        )
        fit(model, x_train, y_train)
        with torch.no_grad():
            report[name] = {
                "train_accuracy": float(
                    (model(x_train).argmax(1) == y_train).float().mean()
                ),
                "test_accuracy": float(
                    (model(x_test).argmax(1) == y_test).float().mean()
                ),
                "parameters": sum(p.numel() for p in model.parameters()),
            }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
