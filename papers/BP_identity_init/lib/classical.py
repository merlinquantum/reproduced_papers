"""Classical context for the MNIST even/odd task: logistic regression.

This baseline is not in the paper. It is trained on the same 700 unit-norm
1024-pixel vectors, with the same optimizer settings and the same data order as
the quantum classifier of Fig. 2, to put the reported accuracies in context. No
advantage claim is drawn from it.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .data import load_amplitude_dataset
from .experiment_inputs import DATA_STREAM, stream_generator

logger = logging.getLogger(__name__)

CLASSICAL_CURVES_FILENAME = "classical_curves.npz"


def _accuracy(
    weights: torch.Tensor,
    biases: torch.Tensor,
    features: torch.Tensor,
    is_even: torch.Tensor,
) -> torch.Tensor:
    """Training accuracy of every model; an image is even when logit > 0."""
    logits = weights @ features.T + biases[:, None]
    return ((logits > 0) == (is_even > 0.5)).to(features.dtype).mean(dim=1)


def run_classical_baseline(
    cfg: dict[str, Any],
    run_dir: Path,
    real_dtype: torch.dtype,
    device: torch.device,
) -> dict[str, Any]:
    """Train logistic regression under the QNN protocol and to convergence.

    Two fits are reported:

    - ``matched_protocol``: ``trials`` models per repetition, zero-initialized,
      Adam with ``training.lr``, one random example per update,
      ``training.iterations`` updates, with the data order of the quantum runs
      (same seed and stream).
    - ``converged``: one model, full-batch Adam with ``classical.converged_lr``
      for ``classical.converged_steps`` steps.

    Parameters
    ----------
    cfg : dict
        Resolved configuration. Uses ``seed``, ``trials``, ``repetitions``,
        ``circuit.num_qubits`` (integer; sets the feature count), ``data``,
        ``data_root``, ``training`` (``lr``, ``iterations``, ``eval_every``) and
        ``classical`` (``converged_steps``, ``converged_lr``).
    run_dir : pathlib.Path
        Run directory. ``classical_curves.npz`` is written there with
        ``rep<r>/eval_iterations`` and ``rep<r>/eval_accuracy``
        ``(evaluations, trials)``.
    real_dtype : torch.dtype
        Real dtype of the models.
    device : torch.device
        Device of the models.

    Returns
    -------
    dict
        Metrics of both fits.
    """
    seed = int(cfg["seed"])
    num_trials = int(cfg["trials"])
    num_repetitions = int(cfg["repetitions"])
    training_cfg = cfg["training"]
    learning_rate = float(training_cfg["lr"])
    num_iterations = int(training_cfg["iterations"])
    eval_every = int(training_cfg["eval_every"])
    converged_steps = int(cfg["classical"]["converged_steps"])
    converged_lr = float(cfg["classical"]["converged_lr"])

    dataset = load_amplitude_dataset(
        cfg["data"], cfg["data_root"], "train", cfg["circuit"]["num_qubits"], real_dtype
    )
    features = dataset["amplitudes"].to(device)
    is_even = dataset["is_even"].to(device)
    num_images, num_features = features.shape
    logger.info(
        "DATASET_READY | dataset=mnist | split=train | images=%d | even=%d | "
        "features=%d",
        num_images,
        int(is_even.sum()),
        num_features,
    )
    logger.info(
        "TRAINING_STARTED | model=logistic_regression | optimizer=adam | lr=%g | "
        "iterations=%d | trials=%d | repetitions=%d",
        learning_rate,
        num_iterations,
        num_trials,
        num_repetitions,
    )

    curves: dict[str, np.ndarray] = {}
    repetition_metrics = []
    for repetition in range(num_repetitions):
        example_indices = torch.randint(
            0,
            num_images,
            (num_iterations, num_trials),
            generator=stream_generator(seed, repetition, DATA_STREAM),
        ).to(device)
        weights = torch.nn.Parameter(
            torch.zeros((num_trials, num_features), dtype=real_dtype, device=device)
        )
        biases = torch.nn.Parameter(
            torch.zeros(num_trials, dtype=real_dtype, device=device)
        )
        optimizer = torch.optim.Adam([weights, biases], lr=learning_rate)
        eval_iterations = [0]
        with torch.no_grad():
            eval_accuracy = [_accuracy(weights, biases, features, is_even)]

        for iteration in range(1, num_iterations + 1):
            batch_indices = example_indices[iteration - 1]
            batch_features = features[batch_indices]
            labels = is_even[batch_indices]
            with torch.no_grad():
                logits = (weights * batch_features).sum(dim=1) + biases
                losses = torch.nn.functional.binary_cross_entropy_with_logits(
                    logits, labels, reduction="none"
                )
                # d(loss)/d(logit) = sigmoid(logit) - label, one example per model.
                logit_slope = torch.sigmoid(logits) - labels
            optimizer.zero_grad(set_to_none=True)
            weights.grad = logit_slope[:, None] * batch_features
            biases.grad = logit_slope
            optimizer.step()
            logger.info(
                "TRAIN_ITERATION_COMPLETED | model=logistic_regression | "
                "repetition=%d | iteration=%d/%d | loss_mean=%.6f | lr=%g",
                repetition,
                iteration,
                num_iterations,
                float(losses.mean()),
                learning_rate,
            )
            if iteration % eval_every == 0 or iteration == num_iterations:
                with torch.no_grad():
                    accuracy = _accuracy(weights, biases, features, is_even)
                eval_iterations.append(iteration)
                eval_accuracy.append(accuracy)
                logger.info(
                    "EVALUATION_COMPLETED | model=logistic_regression | "
                    "repetition=%d | iteration=%d | split=train | "
                    "accuracy_mean=%.6f | accuracy_std=%.6f",
                    repetition,
                    iteration,
                    float(accuracy.mean()),
                    float(accuracy.std()),
                )

        stacked_accuracy = torch.stack(eval_accuracy).cpu().numpy()
        curves[f"rep{repetition}/eval_iterations"] = np.asarray(eval_iterations)
        curves[f"rep{repetition}/eval_accuracy"] = stacked_accuracy
        repetition_metrics.append(
            {
                "repetition": repetition,
                "eval_iterations": eval_iterations,
                "accuracy_mean": stacked_accuracy.mean(axis=1).tolist(),
                "accuracy_std": stacked_accuracy.std(axis=1, ddof=1).tolist(),
            }
        )

    # Converged reference: one model, full-batch gradient, many more updates.
    converged_weights = torch.nn.Parameter(
        torch.zeros((1, num_features), dtype=real_dtype, device=device)
    )
    converged_biases = torch.nn.Parameter(
        torch.zeros(1, dtype=real_dtype, device=device)
    )
    converged_optimizer = torch.optim.Adam(
        [converged_weights, converged_biases], lr=converged_lr
    )
    converged_loss = float("nan")
    for step in range(1, converged_steps + 1):
        converged_optimizer.zero_grad(set_to_none=True)
        logits = (converged_weights @ features.T + converged_biases[:, None])[0]
        loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, is_even)
        loss.backward()
        converged_optimizer.step()
        converged_loss = float(loss.detach())
        logger.info(
            "TRAIN_FULL_BATCH_STEP_COMPLETED | model=logistic_regression | "
            "step=%d/%d | loss=%.6f | lr=%g",
            step,
            converged_steps,
            converged_loss,
            converged_lr,
        )
    with torch.no_grad():
        converged_accuracy = float(
            _accuracy(converged_weights, converged_biases, features, is_even)[0]
        )
    logger.info(
        "EVALUATION_COMPLETED | model=logistic_regression | fit=converged | "
        "split=train | accuracy=%.6f | loss=%.6f",
        converged_accuracy,
        converged_loss,
    )

    curves_path = run_dir / CLASSICAL_CURVES_FILENAME
    np.savez_compressed(curves_path, **curves)
    logger.info("ARTIFACT_WRITTEN | path=%s | arrays=%d", curves_path.name, len(curves))

    final_means = [entry["accuracy_mean"][-1] for entry in repetition_metrics]
    return {
        "experiment": "classical_baseline",
        "model": "logistic_regression",
        "trials": num_trials,
        "repetitions": num_repetitions,
        "iterations": num_iterations,
        "learning_rate": learning_rate,
        "num_images": num_images,
        "num_features": num_features,
        "classical_curves_path": CLASSICAL_CURVES_FILENAME,
        "matched_protocol": {
            "repetitions": repetition_metrics,
            "final_accuracy_mean_per_repetition": final_means,
            "final_accuracy_mean": float(np.mean(final_means)),
            "final_accuracy_std_across_repetitions": float(np.std(final_means)),
        },
        "converged": {
            "steps": converged_steps,
            "learning_rate": converged_lr,
            "train_accuracy": converged_accuracy,
            "train_loss": converged_loss,
        },
    }
