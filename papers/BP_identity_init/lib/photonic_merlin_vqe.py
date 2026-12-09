"""Photonic variational energy minimization on a passive MZI mesh (extension).

This module is a Phase 5 *extension* of the MerLin adaptation. It is not the
paper's VQE: the paper minimizes a Heisenberg Hamiltonian of qubits, whose
``XX`` and ``YY`` terms are not photon-number observables of a passive
interferometer. Here the
energy is a bosonic stand-in that needs no data input, so the same problem can
be posed at every mode count:

    H = sum over neighbouring mode pairs j of  Z_j Z_{j+1},
    Z_j = n_{2j} - n_{2j+1},

on a ring of ``m / 2`` pairs (a single bond when there are two pairs). ``H`` is
diagonal in the photon-number basis, so its exact minimum is the smallest
value over the detected patterns and its ground state is a single Fock state;
the task is to route the photons there, not to build an entangled state.

Everything else follows the photonic gradient experiment
(:mod:`lib.photonic_merlin`): ``m / 2`` photons enter in ``|1,0,1,0,...>``
through the fixed preparation column (without it the input is an eigenstate of
``H`` and identity-like circuits start at a stationary point), then ``M``
blocks of the MZI mesh; the phases of all trials are one batched input of a
``merlin.QuantumLayer`` and gradients come from torch autograd. Training
follows the paper's VQE protocol: Adam, fixed number of updates, all trials of
an arm trained together (Adam acts element-wise, so this equals one optimizer
per trial).
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .experiment_inputs import ANGLE_STREAM, stream_generator
from .photonic_merlin import (
    COMPUTATION_SPACES,
    INPUT_PREPARED_FOCK,
    build_layer,
    expectation_and_gradient,
    sample_phases,
)

logger = logging.getLogger(__name__)

TRAINING_CURVES_FILENAME = "training_curves.npz"
OBJECTIVE_PAIR_RING_ENERGY = "pair_ring_energy"


def pair_ring_bonds(num_modes: int) -> list[tuple[int, int]]:
    """List the neighbouring pairs ``(j, k)`` of mode pairs coupled by ``H``.

    Parameters
    ----------
    num_modes : int
        Number of modes (even); mode pair ``j`` is modes ``(2j, 2j + 1)``.

    Returns
    -------
    list[tuple[int, int]]
        A ring over the ``num_modes / 2`` pairs; with two pairs the ring would
        count the same bond twice, so a single bond is returned.
    """
    num_pairs = num_modes // 2
    if num_pairs == 2:
        return [(0, 1)]
    return [(pair, (pair + 1) % num_pairs) for pair in range(num_pairs)]


def pair_ring_weights(
    output_keys: list, real_dtype: torch.dtype, device: torch.device
) -> torch.Tensor:
    """Return the value of ``H`` for every output occupation pattern.

    Parameters
    ----------
    output_keys : list
        ``layer.output_keys``: one occupation tuple per output probability.
    real_dtype : torch.dtype
        Real dtype of the weights.
    device : torch.device
        Device of the weights.

    Returns
    -------
    torch.Tensor
        Tensor ``(num_outputs,)`` with ``sum_bonds Z_j Z_k`` of each pattern.
    """
    occupations = torch.tensor(
        [tuple(key) for key in output_keys], dtype=real_dtype, device=device
    )
    pair_imbalance = occupations[:, 0::2] - occupations[:, 1::2]
    weights = torch.zeros(occupations.shape[0], dtype=real_dtype, device=device)
    for first, second in pair_ring_bonds(occupations.shape[1]):
        weights += pair_imbalance[:, first] * pair_imbalance[:, second]
    return weights


@torch.no_grad()
def _energies(
    layer, weights: torch.Tensor, phases: torch.Tensor, trial_chunk: int
) -> torch.Tensor:
    """Return the energy of every trial ``(trials,)`` without gradients."""
    return torch.cat(
        [
            layer(phases[start : start + trial_chunk]).to(weights.dtype) @ weights
            for start in range(0, phases.shape[0], trial_chunk)
        ]
    )


def run_merlin_vqe(
    cfg: dict[str, Any],
    run_dir: Path,
    real_dtype: torch.dtype,
    device: torch.device,
) -> dict[str, Any]:
    """Minimize the pair-ring energy for every arm and repetition.

    Parameters
    ----------
    cfg : dict
        Resolved configuration. Uses ``seed``, ``trials``, ``repetitions``,
        ``arms``, ``photonic`` (``input`` must be ``"prepared_fock"``,
        ``num_modes`` as an integer, ``num_blocks``, ``block_depth``,
        ``computation_space``, ``preparation_theta``, ``trial_chunk``) and
        ``training`` (``objective`` must be ``"pair_ring_energy"``,
        ``optimizer`` ``"adam"``, ``lr``, ``iterations``, ``eval_every``).
    run_dir : pathlib.Path
        Run directory. ``training_curves.npz`` is written there with, per
        ``<arm>/rep<r>``: ``train_objective`` ``(iterations, trials)`` (energy
        before each update), ``gradient_variance`` ``(iterations, parameters)``
        (variance across trials of ``dE/dphase``), ``eval_iterations`` and
        ``eval_energy`` ``(evaluations, trials)``; and ``layout/kinds``,
        ``layout/modes``, ``layout/columns`` locating every phase.
    real_dtype : torch.dtype
        Real dtype of the simulation.
    device : torch.device
        Device of the simulation.

    Returns
    -------
    dict
        Metrics in the layout of :func:`lib.training.run_training` for the
        energy objective, plus the hardware-aware description.

    Raises
    ------
    ValueError
        If the configuration asks for an unsupported input, objective or
        optimizer.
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
        raise TypeError("photonic.num_modes must be an integer for merlin_vqe.")
    if photonic_cfg["input"] != INPUT_PREPARED_FOCK:
        raise ValueError("merlin_vqe needs photonic.input = 'prepared_fock'.")
    if training_cfg["objective"] != OBJECTIVE_PAIR_RING_ENERGY:
        raise ValueError(
            f"merlin_vqe supports objective '{OBJECTIVE_PAIR_RING_ENERGY}'."
        )
    if training_cfg["optimizer"] != "adam":
        raise ValueError(
            f"Unsupported optimizer '{training_cfg['optimizer']}'; the paper uses Adam."
        )
    computation_space = photonic_cfg["computation_space"]
    block_depth = int(photonic_cfg["block_depth"])
    num_blocks = int(photonic_cfg["num_blocks"])
    preparation_theta = float(photonic_cfg["preparation_theta"])
    trial_chunk = int(photonic_cfg["trial_chunk"])
    learning_rate = float(training_cfg["lr"])
    num_iterations = int(training_cfg["iterations"])
    eval_every = int(training_cfg["eval_every"])

    logger.info(
        "DATASET_READY | dataset=none | split=none | images=0 | "
        "input=prepared Fock state"
    )
    logger.info(
        "TRAINING_STARTED | model=merlin_photonic_vqe | modes=%d | photons=%d | "
        "objective=%s | optimizer=adam | lr=%g | iterations=%d | trials=%d | "
        "repetitions=%d | arms=%s",
        num_modes,
        num_modes // 2,
        OBJECTIVE_PAIR_RING_ENERGY,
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
    exact_ground_energy = float("nan")
    num_outputs = 0
    input_occupation: list[int] = []
    for repetition in range(num_repetitions):
        for arm in cfg["arms"]:
            arm_name = arm["name"]
            layer, layout, input_occupation = build_layer(
                num_modes,
                block_depth,
                num_blocks,
                arm["structure"],
                preparation_theta,
                computation_space,
                real_dtype,
                device,
            )
            weights = pair_ring_weights(layer.output_keys, real_dtype, device)
            # H is diagonal in the detected patterns, so its minimum over them
            # is the exact ground energy of this detection model.
            exact_ground_energy = float(weights.min())
            num_outputs = len(layer.output_keys)
            curves["layout/kinds"] = layout.kinds
            curves["layout/modes"] = layout.modes
            curves["layout/columns"] = layout.columns
            parameters = torch.nn.Parameter(
                sample_phases(
                    arm["init"],
                    arm["structure"],
                    layout,
                    num_trials,
                    stream_generator(seed, repetition, ANGLE_STREAM),
                    real_dtype,
                ).to(device)
            )
            optimizer = torch.optim.Adam([parameters], lr=learning_rate)
            train_objective = np.zeros((num_iterations, num_trials), dtype=np.float32)
            gradient_variance = np.zeros(
                (num_iterations, layout.num_parameters), dtype=np.float32
            )
            eval_iterations: list[int] = []
            eval_points: list[dict[str, Any]] = []
            eval_energy: list[np.ndarray] = []

            def evaluate(
                iteration: int,
                *,
                layer=layer,
                weights: torch.Tensor = weights,
                parameters: torch.nn.Parameter = parameters,
                arm_name: str = arm_name,
                repetition: int = repetition,
                exact_ground_energy: float = exact_ground_energy,
                eval_iterations: list[int] = eval_iterations,
                eval_points: list[dict[str, Any]] = eval_points,
                eval_energy: list[np.ndarray] = eval_energy,
            ) -> None:
                logger.info(
                    "EVALUATION_STARTED | arm=%s | repetition=%d | iteration=%d",
                    arm_name,
                    repetition,
                    iteration,
                )
                energy = _energies(layer, weights, parameters.detach(), trial_chunk)
                eval_iterations.append(iteration)
                eval_energy.append(energy.cpu().numpy())
                gap = float(energy.mean()) - exact_ground_energy
                eval_points.append(
                    {
                        "iteration": iteration,
                        "energy": {
                            "mean": float(energy.mean()),
                            "std": float(energy.std()),
                        },
                        "gap_to_ground_mean": gap,
                    }
                )
                logger.info(
                    "EVALUATION_COMPLETED | arm=%s | repetition=%d | iteration=%d | "
                    "split=none | energy_mean=%.6f | energy_std=%.6f | "
                    "gap_to_ground=%.6f",
                    arm_name,
                    repetition,
                    iteration,
                    float(energy.mean()),
                    float(energy.std()),
                    gap,
                )

            evaluate(0)
            for iteration in range(1, num_iterations + 1):
                energy, gradient = expectation_and_gradient(
                    layer, weights, parameters.detach(), trial_chunk
                )
                optimizer.zero_grad(set_to_none=True)
                parameters.grad = gradient
                train_objective[iteration - 1] = energy.cpu().numpy()
                gradient_variance[iteration - 1] = gradient.var(dim=0).cpu().numpy()
                optimizer.step()
                logger.info(
                    "TRAIN_ITERATION_COMPLETED | arm=%s | repetition=%d | "
                    "iteration=%d/%d | objective_mean=%.6f | "
                    "gradient_variance_max=%.6e | lr=%g",
                    arm_name,
                    repetition,
                    iteration,
                    num_iterations,
                    float(energy.mean()),
                    float(gradient_variance[iteration - 1].max()),
                    learning_rate,
                )
                if iteration % eval_every == 0 or iteration == num_iterations:
                    evaluate(iteration)

            prefix = f"{arm_name}/rep{repetition}"
            curves[f"{prefix}/train_objective"] = train_objective
            curves[f"{prefix}/gradient_variance"] = gradient_variance
            curves[f"{prefix}/eval_iterations"] = np.asarray(eval_iterations)
            curves[f"{prefix}/eval_energy"] = np.stack(eval_energy)
            arm_metrics[arm_name]["repetitions"].append(
                {"repetition": repetition, "evaluations": eval_points}
            )

    for values in arm_metrics.values():
        final_means = [
            entry["evaluations"][-1]["energy"]["mean"]
            for entry in values["repetitions"]
        ]
        values["final_energy_mean_per_repetition"] = final_means
        values["final_energy_mean"] = float(np.mean(final_means))
        values["final_energy_std_across_repetitions"] = float(np.std(final_means))

    curves_path = run_dir / TRAINING_CURVES_FILENAME
    np.savez_compressed(curves_path, **curves)
    logger.info("ARTIFACT_WRITTEN | path=%s | arrays=%d", curves_path.name, len(curves))

    bonds = pair_ring_bonds(num_modes)
    return {
        "experiment": "merlin_vqe",
        "adaptation": (
            "Phase 5 extension of the MerLin adaptation: a bosonic energy on a "
            "passive mesh, not the paper's Heisenberg VQE"
        ),
        "objective": "energy",
        "hamiltonian": (
            f"sum of Z_j Z_k over the {len(bonds)} bonds {bonds} of mode pairs, "
            "Z_j = n_{2j} - n_{2j+1}"
        ),
        "trials": num_trials,
        "repetitions": num_repetitions,
        "iterations": num_iterations,
        "learning_rate": learning_rate,
        "training_curves_path": TRAINING_CURVES_FILENAME,
        "exact_ground_energy": exact_ground_energy,
        "hardware": {
            "computation_space": computation_space.upper(),
            "detector_model": COMPUTATION_SPACES[computation_space]["detector_model"],
            "photon_number": num_modes // 2,
            "number_of_modes": num_modes,
            "input_state": (
                f"|{','.join(str(count) for count in input_occupation)}> followed by "
                f"a fixed column of MZIs (internal phase {preparation_theta:.6f}) on "
                "mode pairs (0,1), (2,3), ..."
            ),
            "encoding": "none (no data input)",
            "measurement_strategy": (
                "MeasurementStrategy.probs; energy = sum over detected patterns of "
                "probability times the pattern's value of H"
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
