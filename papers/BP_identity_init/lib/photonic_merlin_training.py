"""MerLin adaptation of Fig. 2: a photonic even/odd classifier on MNIST.

This module is a photonic *adaptation*; it is not part of the reproduction of
the paper's qubit experiment.

The image is amplitude-encoded on the collision-free states of ``m`` modes and
``m / 2`` photons, sent through ``num_blocks`` mirrored mesh blocks
(:class:`lib.photonic_merlin.AmplitudeInputModel`) and read out with threshold
detectors (UNBUNCHED space). The observable ``E = <(n0 - n1)(n2 - n3)>`` then
lies in [-1, 1] and ``P(even) = (E + 1) / 2``, as in the paper. Training follows
the paper's protocol: binary cross-entropy, Adam, one random example per
update, all trials of an arm trained together as a batch (Adam acts
element-wise, so this equals one optimizer per trial).
"""

from __future__ import annotations

import logging
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .data import load_amplitude_dataset
from .experiment_inputs import ANGLE_STREAM, DATA_STREAM, stream_generator
from .photonic_merlin import (
    COMPUTATION_SPACES,
    INPUT_MNIST_AMPLITUDE,
    AmplitudeInputModel,
    embed_in_collision_free_space,
    image_qubits_for_modes,
    sample_phases,
)
from .statevector import complex_dtype_for
from .training import binary_cross_entropy, even_probability

logger = logging.getLogger(__name__)

TRAINING_CURVES_FILENAME = "training_curves.npz"


@torch.no_grad()
def evaluate_photonic_classifier(
    model: AmplitudeInputModel,
    phases: torch.Tensor,
    image_states: torch.Tensor,
    is_even: torch.Tensor,
    input_chunk: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Evaluate every trial's classifier on the whole image subset.

    Parameters
    ----------
    model : AmplitudeInputModel
        Photonic model (UNBUNCHED detection).
    phases : torch.Tensor
        Tensor ``(trials, parameters)``.
    image_states : torch.Tensor
        Complex tensor ``(images, inputs)``.
    is_even : torch.Tensor
        Labels ``(images,)``.
    input_chunk : int
        Number of images processed at once (memory control).

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor]
        Accuracy ``(trials,)`` (even when ``P(even) > 0.5``) and mean
        cross-entropy ``(trials,)``.
    """
    isometry = model.isometry(phases)
    correct = torch.zeros(phases.shape[0], dtype=phases.dtype, device=phases.device)
    loss_sum = torch.zeros_like(correct)
    for start in range(0, image_states.shape[0], input_chunk):
        states = image_states[start : start + input_chunk].T[None]
        labels = is_even[start : start + input_chunk]
        probability_even = even_probability(model.expectation(isometry, states))
        correct += ((probability_even > 0.5) == (labels > 0.5)).sum(dim=1)
        loss_sum += binary_cross_entropy(probability_even, labels).sum(dim=1)
    return correct / image_states.shape[0], loss_sum / image_states.shape[0]


def run_merlin_training(
    cfg: dict[str, Any],
    run_dir: Path,
    real_dtype: torch.dtype,
    device: torch.device,
) -> dict[str, Any]:
    """Train the photonic classifier for every arm and repetition.

    Parameters
    ----------
    cfg : dict
        Resolved configuration. Uses ``seed``, ``trials``, ``repetitions``,
        ``arms``, ``data``, ``data_root``, ``photonic`` (``input`` must be
        ``"mnist_amplitude"``, ``num_modes`` as an integer, ``num_blocks``,
        ``block_depth``, ``computation_space`` must be ``"unbunched"``,
        ``trial_chunk``: number of trials per forward/backward pass, a memory
        control that does not change the result) and
        ``training`` (``objective`` must be ``"binary_cross_entropy"``,
        ``optimizer`` ``"adam"``, ``lr``, ``iterations``, ``eval_every``,
        ``eval_input_chunk``).
    run_dir : pathlib.Path
        Run directory. ``training_curves.npz`` is written there with, per
        ``<arm>/rep<r>``: ``train_objective`` ``(iterations, trials)``,
        ``gradient_variance`` and ``expectation_gradient_variance``
        ``(iterations, parameters)`` (variance across trials of the loss
        gradient and of ``dE/dphase``), ``eval_iterations``, ``eval_accuracy``
        and ``eval_loss`` ``(evaluations, trials)``; and ``layout/kinds``,
        ``layout/modes``, ``layout/columns`` locating every phase.
    real_dtype : torch.dtype
        Real dtype of the simulation.
    device : torch.device
        Device of the simulation.

    Returns
    -------
    dict
        Metrics in the layout of :func:`lib.training.run_training`, plus the
        hardware-aware description of the configuration.

    Raises
    ------
    ValueError
        If the configuration asks for an unsupported input, detection model,
        objective or optimizer.
    TypeError
        If ``photonic.num_modes`` is not an integer.
    """
    seed = int(cfg["seed"])
    num_trials = int(cfg["trials"])
    num_repetitions = int(cfg["repetitions"])
    photonic_cfg = cfg["photonic"]
    training_cfg = cfg["training"]
    num_modes = photonic_cfg["num_modes"]
    if not isinstance(num_modes, int):
        raise TypeError("photonic.num_modes must be an integer for merlin_training.")
    if photonic_cfg["input"] != INPUT_MNIST_AMPLITUDE:
        raise ValueError("merlin_training needs photonic.input = 'mnist_amplitude'.")
    computation_space = photonic_cfg["computation_space"]
    if computation_space != "unbunched":
        raise ValueError(
            "merlin_training needs the unbunched computation space: only there "
            "does (n0-n1)(n2-n3) lie in [-1, 1], as P(even) = (E + 1) / 2 requires."
        )
    if training_cfg["objective"] != "binary_cross_entropy":
        raise ValueError("merlin_training supports objective 'binary_cross_entropy'.")
    if training_cfg["optimizer"] != "adam":
        raise ValueError(
            f"Unsupported optimizer '{training_cfg['optimizer']}'; the paper uses Adam."
        )
    block_depth = int(photonic_cfg["block_depth"])
    num_blocks = int(photonic_cfg["num_blocks"])
    learning_rate = float(training_cfg["lr"])
    num_iterations = int(training_cfg["iterations"])
    eval_every = int(training_cfg["eval_every"])
    eval_input_chunk = int(training_cfg["eval_input_chunk"])
    trial_chunk = int(photonic_cfg["trial_chunk"])
    complex_dtype = complex_dtype_for(real_dtype)

    input_dimension = math.comb(num_modes, num_modes // 2)
    image_qubits = image_qubits_for_modes(num_modes)
    dataset = load_amplitude_dataset(
        cfg["data"], cfg["data_root"], "train", image_qubits, real_dtype
    )
    image_states = (
        embed_in_collision_free_space(dataset["amplitudes"], input_dimension)
        .to(device)
        .to(complex_dtype)
    )
    is_even = dataset["is_even"].to(device)
    logger.info(
        "DATASET_READY | dataset=mnist | split=train | images=%d | even=%d | "
        "pixels=%d | input_dimension=%d",
        image_states.shape[0],
        int(is_even.sum()),
        2**image_qubits,
        input_dimension,
    )
    logger.info(
        "TRAINING_STARTED | model=merlin_photonic_classifier | modes=%d | "
        "photons=%d | objective=binary_cross_entropy | optimizer=adam | lr=%g | "
        "iterations=%d | trials=%d | repetitions=%d | arms=%s",
        num_modes,
        num_modes // 2,
        learning_rate,
        num_iterations,
        num_trials,
        num_repetitions,
        ",".join(arm["name"] for arm in cfg["arms"]),
    )

    started = time.perf_counter()
    curves: dict[str, np.ndarray] = {}
    arm_metrics: dict[str, dict[str, Any]] = {
        arm["name"]: {"repetitions": []} for arm in cfg["arms"]
    }
    num_outputs = 0
    for repetition in range(num_repetitions):
        # One random training example per trial and update, shared by all arms.
        example_indices = torch.randint(
            0,
            image_states.shape[0],
            (num_iterations, num_trials),
            generator=stream_generator(seed, repetition, DATA_STREAM),
        ).to(device)
        for arm in cfg["arms"]:
            arm_name = arm["name"]
            model = AmplitudeInputModel(
                num_modes,
                block_depth,
                num_blocks,
                arm["structure"],
                computation_space,
                real_dtype,
                device,
            )
            num_outputs = len(model.output_keys)
            curves["layout/kinds"] = model.layout.kinds
            curves["layout/modes"] = model.layout.modes
            curves["layout/columns"] = model.layout.columns
            parameters = torch.nn.Parameter(
                sample_phases(
                    arm["init"],
                    arm["structure"],
                    model.layout,
                    num_trials,
                    stream_generator(seed, repetition, ANGLE_STREAM),
                    real_dtype,
                ).to(device)
            )
            optimizer = torch.optim.Adam([parameters], lr=learning_rate)
            num_parameters = model.layout.num_parameters
            train_objective = np.zeros((num_iterations, num_trials), dtype=np.float32)
            gradient_variance = np.zeros(
                (num_iterations, num_parameters), dtype=np.float32
            )
            expectation_gradient_variance = np.zeros_like(gradient_variance)
            eval_iterations: list[int] = []
            eval_points: list[dict[str, Any]] = []
            eval_accuracy: list[np.ndarray] = []
            eval_loss: list[np.ndarray] = []

            def evaluate(
                iteration: int,
                *,
                model: AmplitudeInputModel = model,
                parameters: torch.nn.Parameter = parameters,
                arm_name: str = arm_name,
                repetition: int = repetition,
                eval_iterations: list[int] = eval_iterations,
                eval_points: list[dict[str, Any]] = eval_points,
                eval_accuracy: list[np.ndarray] = eval_accuracy,
                eval_loss: list[np.ndarray] = eval_loss,
            ) -> None:
                logger.info(
                    "EVALUATION_STARTED | arm=%s | repetition=%d | iteration=%d",
                    arm_name,
                    repetition,
                    iteration,
                )
                accuracy, mean_loss = evaluate_photonic_classifier(
                    model, parameters.detach(), image_states, is_even, eval_input_chunk
                )
                eval_iterations.append(iteration)
                eval_accuracy.append(accuracy.cpu().numpy())
                eval_loss.append(mean_loss.cpu().numpy())
                eval_points.append(
                    {
                        "iteration": iteration,
                        "accuracy": {
                            "mean": float(accuracy.mean()),
                            "std": float(accuracy.std()),
                        },
                        "loss": {
                            "mean": float(mean_loss.mean()),
                            "std": float(mean_loss.std()),
                        },
                    }
                )
                logger.info(
                    "EVALUATION_COMPLETED | arm=%s | repetition=%d | iteration=%d | "
                    "split=train | accuracy_mean=%.6f | accuracy_std=%.6f | "
                    "loss_mean=%.6f",
                    arm_name,
                    repetition,
                    iteration,
                    float(accuracy.mean()),
                    float(accuracy.std()),
                    float(mean_loss.mean()),
                )

            evaluate(0)
            for iteration in range(1, num_iterations + 1):
                batch_indices = example_indices[iteration - 1]
                input_states = image_states[batch_indices][:, :, None]
                labels = is_even[batch_indices]
                optimizer.zero_grad(set_to_none=True)
                # Trials are independent: the gradient of the summed loss is
                # each trial's own gradient, so the backward pass can be done
                # chunk by chunk (it accumulates into ``parameters.grad``)
                # without changing any number; only the peak memory changes.
                chunk_probabilities = []
                chunk_losses = []
                for start in range(0, num_trials, trial_chunk):
                    chunk = slice(start, start + trial_chunk)
                    chunk_expectation = model.expectation(
                        model.isometry(parameters[chunk]), input_states[chunk]
                    )[:, 0]
                    chunk_probability = even_probability(chunk_expectation)
                    chunk_loss = binary_cross_entropy(chunk_probability, labels[chunk])
                    chunk_loss.sum().backward()
                    chunk_probabilities.append(chunk_probability.detach())
                    chunk_losses.append(chunk_loss.detach())
                probability_even = torch.cat(chunk_probabilities)
                losses = torch.cat(chunk_losses)
                loss_gradient = parameters.grad.detach()
                # dL/dE for L = -[y ln p + (1 - y) ln(1 - p)] with p = (E + 1) / 2;
                # dividing it out gives dE/dphase without a second backward pass.
                loss_slope = -0.5 * (
                    labels / probability_even.detach()
                    - (1 - labels) / (1 - probability_even.detach())
                )
                expectation_gradient = loss_gradient / loss_slope[:, None]
                train_objective[iteration - 1] = losses.detach().cpu().numpy()
                gradient_variance[iteration - 1] = (
                    loss_gradient.var(dim=0).cpu().numpy()
                )
                expectation_gradient_variance[iteration - 1] = (
                    expectation_gradient.var(dim=0).cpu().numpy()
                )
                optimizer.step()
                logger.info(
                    "TRAIN_ITERATION_COMPLETED | arm=%s | repetition=%d | "
                    "iteration=%d/%d | objective_mean=%.6f | "
                    "gradient_variance_max=%.6e | lr=%g",
                    arm_name,
                    repetition,
                    iteration,
                    num_iterations,
                    float(losses.detach().mean()),
                    float(gradient_variance[iteration - 1].max()),
                    learning_rate,
                )
                if iteration % eval_every == 0 or iteration == num_iterations:
                    evaluate(iteration)

            prefix = f"{arm_name}/rep{repetition}"
            curves[f"{prefix}/train_objective"] = train_objective
            curves[f"{prefix}/gradient_variance"] = gradient_variance
            curves[f"{prefix}/expectation_gradient_variance"] = (
                expectation_gradient_variance
            )
            curves[f"{prefix}/eval_iterations"] = np.asarray(eval_iterations)
            curves[f"{prefix}/eval_accuracy"] = np.stack(eval_accuracy)
            curves[f"{prefix}/eval_loss"] = np.stack(eval_loss)
            arm_metrics[arm_name]["repetitions"].append(
                {
                    "repetition": repetition,
                    "evaluations": eval_points,
                }
            )

    for values in arm_metrics.values():
        final_means = [
            entry["evaluations"][-1]["accuracy"]["mean"]
            for entry in values["repetitions"]
        ]
        values["final_accuracy_mean_per_repetition"] = final_means
        values["final_accuracy_mean"] = float(np.mean(final_means))
        values["final_accuracy_std_across_repetitions"] = float(np.std(final_means))

    curves_path = run_dir / TRAINING_CURVES_FILENAME
    np.savez_compressed(curves_path, **curves)
    logger.info("ARTIFACT_WRITTEN | path=%s | arrays=%d", curves_path.name, len(curves))

    return {
        "experiment": "merlin_training",
        "adaptation": "MerLin photonic adaptation (not the paper's qubit experiment)",
        "objective": "binary_cross_entropy",
        "trials": num_trials,
        "repetitions": num_repetitions,
        "iterations": num_iterations,
        "learning_rate": learning_rate,
        "training_curves_path": TRAINING_CURVES_FILENAME,
        "exact_ground_energy": None,
        "hardware": {
            "computation_space": computation_space.upper(),
            "detector_model": COMPUTATION_SPACES[computation_space]["detector_model"],
            "photon_number": num_modes // 2,
            "number_of_modes": num_modes,
            "input_state": (
                f"superposition of the {input_dimension} collision-free states of "
                f"{num_modes // 2} photons in {num_modes} modes (assumed prepared)"
            ),
            "encoding": (
                f"amplitude encoding of MNIST images: {2**image_qubits} pixels "
                f"(bilinear resize), zero-padded to {input_dimension} amplitudes, "
                "unit norm"
            ),
            "measurement_strategy": (
                "MeasurementStrategy.amplitudes(ComputationSpace.FOCK) per input "
                "occupation through the layer's converter and simulation graph; "
                "probabilities for UNBUNCHED detection; observable (n0-n1)(n2-n3); "
                "P(even) = (E + 1) / 2"
            ),
            "postselection": COMPUTATION_SPACES[computation_space]["postselection"],
            "simulator_or_qpu": "MerLin simulator (analytic probabilities, no QPU)",
            "shot_count": "n/a (analytic)",
            "gradients": "exact, torch autograd through the simulation",
            "number_of_outputs": num_outputs,
            "block_depth_columns": block_depth,
            "number_of_blocks": num_blocks,
            "wall_clock_seconds": time.perf_counter() - started,
            "seeds": [
                seed + 1000 * repetition for repetition in range(num_repetitions)
            ],
        },
        "arms": arm_metrics,
    }
