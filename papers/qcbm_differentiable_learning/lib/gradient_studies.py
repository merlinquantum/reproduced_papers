"""Gradient-estimator studies: E1 (paper Eq. 2 validity) and E6 (Appendix B, Fig. 7).

E1 compares the parameter-shift gradient of Eq. (2) with the exact autograd gradient and
a central finite difference, and measures bias and spread of the sampled estimator as the
number of measurements ``N`` grows.

E6 measures the layerwise distribution of exact gradient entries at random parameters
(no vanishing or exploding gradients with depth) and the variance of the sampled
gradient against ``N``.
"""

from __future__ import annotations

import logging

import numpy as np

from .objective import QcbmObjective

logger = logging.getLogger(__name__)


def sampled_gradient_copies(
    objective: QcbmObjective,
    theta: np.ndarray,
    probe_indices: np.ndarray,
    measurement_batch_size: int,
    num_copies: int,
) -> np.ndarray:
    """Independent sampled estimates of Eq. (2) restricted to some parameters.

    Only the circuits needed by the probed parameters are simulated (once); each copy
    redraws all measurement histograms. Returns an array ``(num_copies, len(probe))``.
    """
    shift = (np.pi / 2.0) * np.eye(len(theta))[probe_indices]
    batch = np.concatenate(
        [theta[None, :], theta[None, :] + shift, theta[None, :] - shift]
    )
    exact_probabilities = objective.probabilities(batch)
    count = len(probe_indices)
    estimates = np.empty((num_copies, count))
    for copy in range(num_copies):
        histograms = objective.sample_histograms(
            exact_probabilities, measurement_batch_size
        )
        direction = objective.mmd.kernel_times_difference(
            histograms[0], objective.training_distribution
        )
        estimates[copy] = (
            histograms[1 : count + 1] - histograms[count + 1 :]
        ) @ direction
    return estimates


def run_gradient_check(
    objective: QcbmObjective, cfg: dict, rng: np.random.Generator
) -> dict:
    """E1: Eq. (2) against exact autograd and finite differences, plus shot-noise scaling."""
    settings = cfg["gradient_check"]
    num_parameters = objective.num_parameters
    draws = []
    for draw in range(settings["num_parameter_draws"]):
        theta = rng.uniform(0.0, 2.0 * np.pi, num_parameters)
        autograd = objective.autograd_evaluation(theta).gradient
        shift = objective.parameter_shift_evaluation(
            theta, measurement_batch_size=0
        ).gradient
        finite = objective.finite_difference_gradient(
            theta, settings["finite_difference_delta"]
        )
        scale = np.abs(autograd).max()
        record = {
            "draw": draw,
            "max_abs_gradient": float(scale),
            "shift_vs_autograd_max_abs_error": float(np.abs(shift - autograd).max()),
            "finite_difference_vs_autograd_max_abs_error": float(
                np.abs(finite - autograd).max()
            ),
            "shift_vs_autograd_relative_l2": float(
                np.linalg.norm(shift - autograd) / np.linalg.norm(autograd)
            ),
        }
        draws.append(record)
        logger.info(
            "GRADIENT_DRAW_COMPLETED | draw=%d/%d | shift_vs_autograd=%.3e | fd_vs_autograd=%.3e",
            draw + 1,
            settings["num_parameter_draws"],
            record["shift_vs_autograd_max_abs_error"],
            record["finite_difference_vs_autograd_max_abs_error"],
        )

    theta = rng.uniform(0.0, 2.0 * np.pi, num_parameters)
    exact = objective.autograd_evaluation(theta).gradient
    probe = rng.choice(
        num_parameters,
        size=min(settings["num_probe_parameters"], num_parameters),
        replace=False,
    )
    scaling = []
    for batch_size in settings["measurement_batch_sizes"]:
        copies = sampled_gradient_copies(
            objective, theta, probe, batch_size, settings["num_copies"]
        )
        spread = copies.std(axis=0, ddof=1)
        standard_error = spread / np.sqrt(settings["num_copies"])
        record = {
            "measurement_batch_size": batch_size,
            "mean_abs_bias": float(np.abs(copies.mean(axis=0) - exact[probe]).mean()),
            "max_abs_bias_in_standard_errors": float(
                (
                    np.abs(copies.mean(axis=0) - exact[probe])
                    / np.maximum(standard_error, 1e-300)
                ).max()
            ),
            "mean_std": float(spread.mean()),
            "mean_std_times_sqrt_n": float((spread * np.sqrt(batch_size)).mean()),
        }
        scaling.append(record)
        logger.info(
            "SHOT_NOISE_COMPLETED | n=%d | mean_std=%.3e | std_sqrt_n=%.3e | max_bias_se=%.2f",
            batch_size,
            record["mean_std"],
            record["mean_std_times_sqrt_n"],
            record["max_abs_bias_in_standard_errors"],
        )
    return {
        "num_parameters": num_parameters,
        "draws": draws,
        "shift_vs_autograd_max_abs_error": max(
            d["shift_vs_autograd_max_abs_error"] for d in draws
        ),
        "finite_difference_vs_autograd_max_abs_error": max(
            d["finite_difference_vs_autograd_max_abs_error"] for d in draws
        ),
        "shot_noise_scaling": scaling,
    }


def run_gradient_stats(
    objective: QcbmObjective, cfg: dict, rng: np.random.Generator
) -> dict:
    """E6: layerwise exact gradient statistics and sampled-gradient variance against ``N``."""
    settings = cfg["gradient_stats"]
    circuit = objective.circuit
    layer_of_parameter = circuit.layer_of_parameter()
    group_of_parameter = np.minimum(
        layer_of_parameter * settings["num_layer_groups"] // (circuit.depth + 1),
        settings["num_layer_groups"] - 1,
    )
    pooled = [[] for _ in range(settings["num_layer_groups"])]
    for draw in range(settings["num_parameter_draws"]):
        theta = rng.uniform(0.0, 2.0 * np.pi, circuit.num_parameters)
        gradient = objective.autograd_evaluation(theta).gradient
        for group in range(settings["num_layer_groups"]):
            pooled[group].append(gradient[group_of_parameter == group])
        logger.info(
            "GRADIENT_DRAW_COMPLETED | draw=%d/%d",
            draw + 1,
            settings["num_parameter_draws"],
        )
    groups = []
    for group, chunks in enumerate(pooled):
        values = np.concatenate(chunks)
        layers = layer_of_parameter[group_of_parameter == group]
        groups.append(
            {
                "group": group,
                "layers": [int(layers.min()), int(layers.max())],
                "mean": float(values.mean()),
                "std": float(values.std()),
                "mean_abs": float(np.abs(values).mean()),
                "num_values": int(len(values)),
            }
        )
    stds = np.array([g["std"] for g in groups])

    theta = rng.uniform(0.0, 2.0 * np.pi, circuit.num_parameters)
    probe = rng.choice(
        circuit.num_parameters,
        size=min(settings["num_probe_parameters"], circuit.num_parameters),
        replace=False,
    )
    variance_by_n = []
    for batch_size in settings["measurement_batch_sizes"]:
        copies = sampled_gradient_copies(
            objective, theta, probe, batch_size, settings["num_copies"]
        )
        variance_by_n.append(
            {
                "measurement_batch_size": batch_size,
                "mean_variance": float(copies.var(axis=0, ddof=1).mean()),
            }
        )
        logger.info(
            "VARIANCE_COMPLETED | n=%d | mean_variance=%.3e",
            batch_size,
            variance_by_n[-1]["mean_variance"],
        )
    sizes = np.array([v["measurement_batch_size"] for v in variance_by_n], dtype=float)
    variances = np.array([v["mean_variance"] for v in variance_by_n])
    slope = (
        float(np.polyfit(np.log(sizes), np.log(variances), 1)[0])
        if len(sizes) > 1
        else float("nan")
    )
    return {
        "depth": circuit.depth,
        "layer_groups": groups,
        "max_over_min_group_std": float(stds.max() / stds.min()),
        "variance_vs_measurements": variance_by_n,
        "variance_loglog_slope": slope,
    }
