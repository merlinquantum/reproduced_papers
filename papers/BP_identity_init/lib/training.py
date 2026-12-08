"""Adam training of the layered circuit: VQE (Fig. 4) and MNIST QNN (Fig. 2).

All ``trials`` circuits of one arm are trained together as a batch. Adam acts
element-wise and the objective of a trial depends only on that trial's
parameters, so one Adam optimizer over the ``(trials, layers, qubits)`` tensor
is the same as one independent Adam optimizer per trial.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .circuits import LayeredCircuit, expectation_and_gradient, run_circuit
from .data import load_amplitude_dataset
from .experiment_inputs import (
    DATA_STREAM,
    build_arm_circuit,
    build_fixed_input_state,
    stream_generator,
)
from .observables import build_observable, ground_state_energy
from .statevector import complex_dtype_for, expectation_values

logger = logging.getLogger(__name__)

TRAINING_CURVES_FILENAME = "training_curves.npz"
OBJECTIVE_ENERGY = "energy"
OBJECTIVE_BINARY_CROSS_ENTROPY = "binary_cross_entropy"
# P(even) = (<ZZ> + 1) / 2 can reach exactly 0 or 1; the clamp keeps the
# cross-entropy and its derivative finite.
PROBABILITY_CLAMP = 1e-7


def even_probability(expectation: torch.Tensor) -> torch.Tensor:
    """Map ``<ZZ>`` to ``P(even) = (<ZZ> + 1) / 2`` (Grant et al., Sec. 4.2).

    Parameters
    ----------
    expectation : torch.Tensor
        Expectation values of ZZ in [-1, 1].

    Returns
    -------
    torch.Tensor
        Probabilities clamped to ``[1e-7, 1 - 1e-7]``.
    """
    return ((expectation + 1) / 2).clamp(PROBABILITY_CLAMP, 1 - PROBABILITY_CLAMP)


def binary_cross_entropy(
    probability_even: torch.Tensor, is_even: torch.Tensor
) -> torch.Tensor:
    """Per-example binary cross-entropy of Grant et al., Eq. 11.

    Parameters
    ----------
    probability_even : torch.Tensor
        Predicted ``P(even)``.
    is_even : torch.Tensor
        Labels: 1 for even digits, 0 for odd digits.

    Returns
    -------
    torch.Tensor
        Loss per example, same shape as the inputs.
    """
    return -(
        is_even * torch.log(probability_even)
        + (1 - is_even) * torch.log(1 - probability_even)
    )


@torch.no_grad()
def evaluate_classifier(
    circuit: LayeredCircuit,
    amplitudes: torch.Tensor,
    is_even: torch.Tensor,
    observable: torch.Tensor,
    input_chunk: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Evaluate every trial's classifier on the whole image subset.

    Parameters
    ----------
    circuit : LayeredCircuit
        Circuit batch.
    amplitudes : torch.Tensor
        Real tensor ``(images, 2**qubits)``.
    is_even : torch.Tensor
        Labels ``(images,)``.
    observable : torch.Tensor
        ZZ diagonal.
    input_chunk : int
        Number of images simulated at once per trial (memory control).

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor]
        Accuracy ``(trials,)`` (an image is classified even when
        ``P(even) > 0.5``) and mean cross-entropy ``(trials,)``.
    """
    num_trials = circuit.num_trials
    complex_dtype = complex_dtype_for(circuit.angles.dtype)
    correct = torch.zeros(num_trials, dtype=circuit.angles.dtype, device=is_even.device)
    loss_sum = torch.zeros_like(correct)
    for start in range(0, amplitudes.shape[0], input_chunk):
        chunk = amplitudes[start : start + input_chunk].to(complex_dtype)
        labels = is_even[start : start + input_chunk]
        output_state = run_circuit(circuit, chunk.T[None].expand(num_trials, -1, -1))
        probability_even = even_probability(
            expectation_values(output_state, observable)
        )
        predicted_even = probability_even > 0.5
        correct += (predicted_even == (labels > 0.5)).sum(dim=1)
        loss_sum += binary_cross_entropy(probability_even, labels).sum(dim=1)
    return correct / amplitudes.shape[0], loss_sum / amplitudes.shape[0]


def _summarize_across_trials(values: torch.Tensor) -> dict[str, float]:
    return {"mean": float(values.mean()), "std": float(values.std())}


@dataclass
class _TrainingContext:
    """Everything shared by all arms and repetitions of one run."""

    objective: str
    observable: torch.Tensor
    learning_rate: float
    num_iterations: int
    eval_every: int
    eval_input_chunk: int | None
    exact_ground_energy: float | None
    amplitudes: torch.Tensor | None
    is_even: torch.Tensor | None


def _evaluate_arm(
    context: _TrainingContext,
    circuit: LayeredCircuit,
    fixed_input_state: torch.Tensor | None,
    arm_name: str,
    repetition: int,
    iteration: int,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Evaluate one arm; return the summary point and the per-trial arrays."""
    logger.info(
        "EVALUATION_STARTED | arm=%s | repetition=%d | iteration=%d",
        arm_name,
        repetition,
        iteration,
    )
    point: dict[str, Any] = {"iteration": iteration}
    if context.objective == OBJECTIVE_ENERGY:
        with torch.no_grad():
            energy = expectation_values(
                run_circuit(circuit, fixed_input_state), context.observable
            )[:, 0]
        point["energy"] = _summarize_across_trials(energy)
        point["gap_to_ground_mean"] = (
            point["energy"]["mean"] - context.exact_ground_energy
        )
        logger.info(
            "EVALUATION_COMPLETED | arm=%s | repetition=%d | iteration=%d | "
            "energy_mean=%.6f | energy_std=%.6f | gap_to_ground=%.6f",
            arm_name,
            repetition,
            iteration,
            point["energy"]["mean"],
            point["energy"]["std"],
            point["gap_to_ground_mean"],
        )
        return point, {"eval_energy": energy.cpu().numpy()}

    accuracy, mean_loss = evaluate_classifier(
        circuit,
        context.amplitudes,
        context.is_even,
        context.observable,
        context.eval_input_chunk,
    )
    point["accuracy"] = _summarize_across_trials(accuracy)
    point["loss"] = _summarize_across_trials(mean_loss)
    logger.info(
        "EVALUATION_COMPLETED | arm=%s | repetition=%d | iteration=%d | "
        "split=train | accuracy_mean=%.6f | accuracy_std=%.6f | loss_mean=%.6f",
        arm_name,
        repetition,
        iteration,
        point["accuracy"]["mean"],
        point["accuracy"]["std"],
        point["loss"]["mean"],
    )
    return point, {
        "eval_accuracy": accuracy.cpu().numpy(),
        "eval_loss": mean_loss.cpu().numpy(),
    }


def _train_arm(
    context: _TrainingContext,
    circuit: LayeredCircuit,
    fixed_input_state: torch.Tensor | None,
    example_indices: torch.Tensor | None,
    arm_name: str,
    repetition: int,
) -> tuple[list[dict[str, Any]], dict[str, np.ndarray]]:
    """Train one arm of one repetition; return its evaluations and arrays."""
    num_iterations = context.num_iterations
    complex_dtype = complex_dtype_for(circuit.angles.dtype)
    parameters = torch.nn.Parameter(circuit.angles)
    circuit.angles = parameters
    optimizer = torch.optim.Adam([parameters], lr=context.learning_rate)

    train_objective = np.zeros((num_iterations, circuit.num_trials), dtype=np.float32)
    gradient_variance = np.zeros(
        (num_iterations, circuit.num_layers, circuit.num_qubits), dtype=np.float32
    )
    expectation_gradient_variance = np.zeros_like(gradient_variance)
    eval_iterations: list[int] = []
    eval_points: list[dict[str, Any]] = []
    eval_arrays: dict[str, list[np.ndarray]] = {}

    def evaluate(iteration: int) -> None:
        point, arrays = _evaluate_arm(
            context, circuit, fixed_input_state, arm_name, repetition, iteration
        )
        eval_iterations.append(iteration)
        eval_points.append(point)
        for name, values in arrays.items():
            eval_arrays.setdefault(name, []).append(values)

    evaluate(0)
    for iteration in range(1, num_iterations + 1):
        if context.objective == OBJECTIVE_ENERGY:
            objective_values, objective_gradient = expectation_and_gradient(
                circuit, fixed_input_state, context.observable
            )
        else:
            batch_indices = example_indices[iteration - 1]
            input_state = context.amplitudes[batch_indices][:, :, None].to(
                complex_dtype
            )
            labels = context.is_even[batch_indices]
            expectation, expectation_gradient = expectation_and_gradient(
                circuit, input_state, context.observable
            )
            probability_even = even_probability(expectation)
            objective_values = binary_cross_entropy(probability_even, labels)
            # dL/dE for L = -[y ln p + (1 - y) ln(1 - p)] with p = (E + 1) / 2.
            loss_slope = -0.5 * (
                labels / probability_even - (1 - labels) / (1 - probability_even)
            )
            objective_gradient = loss_slope[:, None, None] * expectation_gradient
            expectation_gradient_variance[iteration - 1] = (
                expectation_gradient.var(dim=0).cpu().numpy()
            )

        train_objective[iteration - 1] = objective_values.cpu().numpy()
        gradient_variance[iteration - 1] = objective_gradient.var(dim=0).cpu().numpy()
        optimizer.zero_grad(set_to_none=True)
        parameters.grad = objective_gradient
        optimizer.step()
        logger.info(
            "TRAIN_ITERATION_COMPLETED | arm=%s | repetition=%d | iteration=%d/%d | "
            "objective_mean=%.6f | gradient_variance_max=%.6e | lr=%g",
            arm_name,
            repetition,
            iteration,
            num_iterations,
            float(objective_values.mean()),
            float(gradient_variance[iteration - 1].max()),
            context.learning_rate,
        )
        if iteration % context.eval_every == 0 or iteration == num_iterations:
            evaluate(iteration)

    arrays: dict[str, np.ndarray] = {
        "train_objective": train_objective,
        "gradient_variance": gradient_variance,
        "eval_iterations": np.asarray(eval_iterations),
    }
    for name, values in eval_arrays.items():
        arrays[name] = np.stack(values)
    if context.objective == OBJECTIVE_BINARY_CROSS_ENTROPY:
        arrays["expectation_gradient_variance"] = expectation_gradient_variance
    return eval_points, arrays


def run_training(
    cfg: dict[str, Any],
    run_dir: Path,
    real_dtype: torch.dtype,
    device: torch.device,
) -> dict[str, Any]:
    """Train every arm for every repetition and write the training curves.

    Parameters
    ----------
    cfg : dict
        Resolved configuration. Uses ``seed``, ``trials``, ``repetitions``,
        ``circuit`` (``num_qubits`` as an integer), ``arms``, ``input_state``
        (energy objective), ``observable``, ``training`` (``objective``,
        ``optimizer``, ``lr``, ``iterations``, ``eval_every`` and, for the
        cross-entropy objective, ``eval_input_chunk``), and for the
        cross-entropy objective ``data`` and ``data_root``.
    run_dir : pathlib.Path
        Run directory. ``training_curves.npz`` is written there with, for every
        ``<arm>/rep<r>``: ``train_objective`` ``(iterations, trials)`` (the
        objective seen by each update, i.e. before it), ``gradient_variance``
        ``(iterations, layers, qubits)`` (variance across trials of the
        objective gradient), ``eval_iterations`` and the evaluation arrays
        ``(evaluations, trials)``: ``eval_energy``, or ``eval_accuracy`` and
        ``eval_loss``. The cross-entropy objective also stores
        ``expectation_gradient_variance`` (variance of ``d<ZZ>/dtheta``).
    real_dtype : torch.dtype
        Real dtype of the simulation.
    device : torch.device
        Device of the simulation.

    Returns
    -------
    dict
        Metrics per arm: evaluation curves (mean and standard deviation across
        trials) per repetition and the final values across repetitions.

    Raises
    ------
    ValueError
        If the objective or optimizer is unsupported.
    TypeError
        If ``circuit.num_qubits`` is not an integer.
    """
    seed = int(cfg["seed"])
    num_trials = int(cfg["trials"])
    num_repetitions = int(cfg["repetitions"])
    circuit_cfg = cfg["circuit"]
    num_qubits = circuit_cfg["num_qubits"]
    if not isinstance(num_qubits, int):
        raise TypeError("circuit.num_qubits must be an integer for training.")
    training_cfg = cfg["training"]
    objective = training_cfg["objective"]
    if objective not in (OBJECTIVE_ENERGY, OBJECTIVE_BINARY_CROSS_ENTROPY):
        raise ValueError(f"Unknown training objective '{objective}'.")
    if training_cfg["optimizer"] != "adam":
        raise ValueError(
            f"Unsupported optimizer '{training_cfg['optimizer']}'; the paper uses Adam."
        )
    num_iterations = int(training_cfg["iterations"])
    observable = build_observable(cfg["observable"], num_qubits, real_dtype, device)

    amplitudes = is_even = None
    exact_ground_energy = None
    eval_input_chunk = None
    if objective == OBJECTIVE_BINARY_CROSS_ENTROPY:
        eval_input_chunk = int(training_cfg["eval_input_chunk"])
        dataset = load_amplitude_dataset(
            cfg["data"], cfg["data_root"], "train", num_qubits, real_dtype
        )
        amplitudes = dataset["amplitudes"].to(device)
        is_even = dataset["is_even"].to(device)
        logger.info(
            "DATASET_READY | dataset=mnist | split=train | images=%d | even=%d | "
            "amplitudes=%d",
            amplitudes.shape[0],
            int(is_even.sum()),
            amplitudes.shape[1],
        )
    else:
        exact_ground_energy = ground_state_energy(observable)
        logger.info(
            "DATASET_READY | dataset=none | split=none | images=0 | "
            "exact_ground_energy=%.8f",
            exact_ground_energy,
        )

    context = _TrainingContext(
        objective=objective,
        observable=observable,
        learning_rate=float(training_cfg["lr"]),
        num_iterations=num_iterations,
        eval_every=int(training_cfg["eval_every"]),
        eval_input_chunk=eval_input_chunk,
        exact_ground_energy=exact_ground_energy,
        amplitudes=amplitudes,
        is_even=is_even,
    )
    logger.info(
        "TRAINING_STARTED | objective=%s | optimizer=adam | lr=%g | iterations=%d | "
        "trials=%d | repetitions=%d | arms=%s",
        objective,
        context.learning_rate,
        num_iterations,
        num_trials,
        num_repetitions,
        ",".join(arm["name"] for arm in cfg["arms"]),
    )

    curves: dict[str, np.ndarray] = {}
    metrics: dict[str, Any] = {
        "experiment": "training",
        "objective": objective,
        "trials": num_trials,
        "repetitions": num_repetitions,
        "iterations": num_iterations,
        "learning_rate": context.learning_rate,
        "training_curves_path": TRAINING_CURVES_FILENAME,
        "exact_ground_energy": exact_ground_energy,
        "arms": {arm["name"]: {"repetitions": []} for arm in cfg["arms"]},
    }

    for repetition in range(num_repetitions):
        fixed_input_state = None
        example_indices = None
        if objective == OBJECTIVE_ENERGY:
            fixed_input_state = build_fixed_input_state(
                cfg["input_state"],
                num_trials,
                num_qubits,
                float(circuit_cfg["angle_scale"]),
                seed,
                repetition,
                real_dtype,
                device,
            )
        else:
            # One random training example per trial and per update (paper: "a
            # single randomly selected MNIST example used for each update").
            # Drawn once per repetition so every arm sees the same data order.
            example_indices = torch.randint(
                0,
                amplitudes.shape[0],
                (num_iterations, num_trials),
                generator=stream_generator(seed, repetition, DATA_STREAM),
            ).to(device)

        for arm in cfg["arms"]:
            circuit = build_arm_circuit(
                arm,
                circuit_cfg,
                num_trials,
                num_qubits,
                seed,
                repetition,
                real_dtype,
                device,
            )
            eval_points, arrays = _train_arm(
                context,
                circuit,
                fixed_input_state,
                example_indices,
                arm["name"],
                repetition,
            )
            for name, values in arrays.items():
                curves[f"{arm['name']}/rep{repetition}/{name}"] = values
            metrics["arms"][arm["name"]]["repetitions"].append(
                {"repetition": repetition, "evaluations": eval_points}
            )

    primary_key = "energy" if objective == OBJECTIVE_ENERGY else "accuracy"
    for arm_metrics in metrics["arms"].values():
        final_means = [
            entry["evaluations"][-1][primary_key]["mean"]
            for entry in arm_metrics["repetitions"]
        ]
        arm_metrics[f"final_{primary_key}_mean_per_repetition"] = final_means
        arm_metrics[f"final_{primary_key}_mean"] = float(np.mean(final_means))
        arm_metrics[f"final_{primary_key}_std_across_repetitions"] = float(
            np.std(final_means)
        )

    curves_path = run_dir / TRAINING_CURVES_FILENAME
    np.savez_compressed(curves_path, **curves)
    logger.info("ARTIFACT_WRITTEN | path=%s | arrays=%d", curves_path.name, len(curves))
    return metrics
