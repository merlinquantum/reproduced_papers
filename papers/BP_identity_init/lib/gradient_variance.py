"""Gradient variance across trials at initialization (Figs. 1 and 3).

For every qubit count, repetition and arm, ``trials`` circuits are drawn, the
exact gradient of ``E = <psi| U^dagger H U |psi>`` with respect to every
parameter is computed, and its sample variance across the trials is stored as a
``(layers, qubits)`` map. Fig. 1 reads one entry of that map as a function of
the qubit count; Fig. 3 shows the whole map for the 7-qubit VQE circuit.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .circuits import expectation_and_gradient
from .data import load_amplitude_dataset
from .experiment_inputs import build_arm_circuit, build_fixed_input_state
from .observables import build_observable

logger = logging.getLogger(__name__)

VARIANCE_MAPS_FILENAME = "gradient_variance_maps.npz"


def _log_linear_slope(qubit_counts: list[int], variances: list[float]) -> float | None:
    """Slope of ``ln(variance)`` against the qubit count, or None if undefined."""
    if len(qubit_counts) < 2 or any(variance <= 0 for variance in variances):
        return None
    slope, _ = np.polyfit(np.asarray(qubit_counts), np.log(np.asarray(variances)), 1)
    return float(slope)


def run_gradient_variance(
    cfg: dict[str, Any],
    run_dir: Path,
    real_dtype: torch.dtype,
    device: torch.device,
) -> dict[str, Any]:
    """Run the gradient-variance experiment and write the variance maps.

    Parameters
    ----------
    cfg : dict
        Resolved configuration. Uses ``seed``, ``trials``, ``repetitions``,
        ``circuit`` (``num_qubits`` as a list), ``arms``, ``input_state``,
        ``observable``, ``reported_parameters`` and, for MNIST inputs, ``data``
        and ``data_root``.
    run_dir : pathlib.Path
        Run directory. ``gradient_variance_maps.npz`` is written there with one
        array ``<arm>/n<qubits>/rep<r>`` of shape ``(layers, qubits)`` per
        combination.
    real_dtype : torch.dtype
        Real dtype of the simulation.
    device : torch.device
        Device of the simulation.

    Returns
    -------
    dict
        Metrics: for every arm and reported parameter, the variance per qubit
        count (per repetition, mean and standard deviation across repetitions)
        and the log-linear slope against the qubit count; for every arm and
        qubit count, summary statistics of the whole map.

    Raises
    ------
    TypeError
        If ``circuit.num_qubits`` is not a list.
    """
    seed = int(cfg["seed"])
    num_trials = int(cfg["trials"])
    num_repetitions = int(cfg["repetitions"])
    circuit_cfg = cfg["circuit"]
    qubit_counts = circuit_cfg["num_qubits"]
    if not isinstance(qubit_counts, list):
        raise TypeError("circuit.num_qubits must be a list for gradient_variance.")
    arms = cfg["arms"]
    input_cfg = cfg["input_state"]
    reported_parameters = cfg["reported_parameters"]
    uses_mnist = input_cfg["kind"] == "mnist_amplitude"

    logger.info(
        "DATASET_READY | dataset=%s | split=%s | images=%s",
        cfg["data"]["dataset"] if uses_mnist else "none",
        "train" if uses_mnist else "none",
        cfg["data"]["num_images"] if uses_mnist else 0,
    )

    variance_maps: dict[str, np.ndarray] = {}
    for num_qubits in qubit_counts:
        observable = build_observable(cfg["observable"], num_qubits, real_dtype, device)
        amplitudes = None
        if uses_mnist:
            amplitudes = load_amplitude_dataset(
                cfg["data"], cfg["data_root"], "train", num_qubits, real_dtype
            )["amplitudes"]
        for repetition in range(num_repetitions):
            input_state = build_fixed_input_state(
                input_cfg,
                num_trials,
                num_qubits,
                float(circuit_cfg["angle_scale"]),
                seed,
                repetition,
                real_dtype,
                device,
                amplitudes,
            )
            for arm in arms:
                logger.info(
                    "EVALUATION_STARTED | arm=%s | qubits=%d | repetition=%d | "
                    "trials=%d",
                    arm["name"],
                    num_qubits,
                    repetition,
                    num_trials,
                )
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
                _, gradients = expectation_and_gradient(
                    circuit, input_state, observable
                )
                # Unbiased sample variance across the trials, per parameter.
                variance_map = gradients.var(dim=0).cpu().numpy()
                key = f"{arm['name']}/n{num_qubits}/rep{repetition}"
                variance_maps[key] = variance_map
                logger.info(
                    "EVALUATION_COMPLETED | arm=%s | qubits=%d | repetition=%d | "
                    "variance_median=%.6e | variance_max=%.6e",
                    arm["name"],
                    num_qubits,
                    repetition,
                    float(np.median(variance_map)),
                    float(variance_map.max()),
                )

    maps_path = run_dir / VARIANCE_MAPS_FILENAME
    np.savez_compressed(maps_path, **variance_maps)
    logger.info(
        "ARTIFACT_WRITTEN | path=%s | arrays=%d", maps_path.name, len(variance_maps)
    )

    metrics: dict[str, Any] = {
        "experiment": "gradient_variance",
        "trials": num_trials,
        "repetitions": num_repetitions,
        "qubit_counts": qubit_counts,
        "variance_maps_path": VARIANCE_MAPS_FILENAME,
        "arms": {},
    }
    for arm in arms:
        arm_name = arm["name"]
        arm_metrics: dict[str, Any] = {"reported_parameters": {}, "map_summary": {}}
        for parameter in reported_parameters:
            per_qubit_count: dict[str, Any] = {}
            mean_variances = []
            for num_qubits in qubit_counts:
                values = [
                    float(
                        variance_maps[f"{arm_name}/n{num_qubits}/rep{repetition}"][
                            parameter["layer"], parameter["qubit"]
                        ]
                    )
                    for repetition in range(num_repetitions)
                ]
                mean_variances.append(float(np.mean(values)))
                per_qubit_count[str(num_qubits)] = {
                    "per_repetition": values,
                    "mean": float(np.mean(values)),
                    "std_across_repetitions": float(np.std(values)),
                }
            arm_metrics["reported_parameters"][parameter["name"]] = {
                "layer": parameter["layer"],
                "qubit": parameter["qubit"],
                "variance_by_qubit_count": per_qubit_count,
                "log_linear_slope_per_qubit": _log_linear_slope(
                    qubit_counts, mean_variances
                ),
            }
        for num_qubits in qubit_counts:
            mean_map = np.mean(
                [
                    variance_maps[f"{arm_name}/n{num_qubits}/rep{repetition}"]
                    for repetition in range(num_repetitions)
                ],
                axis=0,
            )
            arm_metrics["map_summary"][str(num_qubits)] = {
                "min": float(mean_map.min()),
                "median": float(np.median(mean_map)),
                "max": float(mean_map.max()),
                "mean_over_qubits_by_layer": mean_map.mean(axis=1).tolist(),
            }
        metrics["arms"][arm_name] = arm_metrics
    return metrics
