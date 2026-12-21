"""Scalar summaries of training trajectories and aggregation over seeds."""

from __future__ import annotations

import math

import numpy as np

TEST_ACCURACY_TARGETS = (0.95, 1.0)


def theta_distance(theta, target, period: float = 2 * math.pi) -> np.ndarray:
    """Return the distance between ``theta`` and ``target`` modulo ``period``.

    The feature map is ``2 pi``-periodic in the ``Ry`` angle up to a global
    sign, and the kernel is not ``pi``-periodic (checked in
    ``tests/test_feature_map.py``). The paper's figures nevertheless fold
    ``theta`` modulo ``pi``; both conventions are reported.

    Parameters
    ----------
    theta, target : float or numpy.ndarray
        Angles in radians.
    period : float
        Folding period. Default value is ``2 * pi``.

    Returns
    -------
    numpy.ndarray
        Distances in ``[0, period / 2]``.
    """
    difference = np.asarray(theta, dtype=np.float64) - np.asarray(target)
    return np.abs((difference + period / 2) % period - period / 2)


def rolling_mean(values: np.ndarray, window: int) -> np.ndarray:
    """Return the trailing mean over at most ``window`` entries.

    Parameters
    ----------
    values : numpy.ndarray
        One-dimensional array.
    window : int
        Window length. Early entries average over the entries available.

    Returns
    -------
    numpy.ndarray
        Array of the same length as ``values``.
    """
    cumulative = np.concatenate(([0.0], np.cumsum(values, dtype=np.float64)))
    ends = np.arange(1, len(values) + 1)
    starts = np.maximum(ends - window, 0)
    return (cumulative[ends] - cumulative[starts]) / (ends - starts)


def summarize_trajectory(trajectory: dict, rolling_window: int) -> dict:
    """Reduce one trajectory to the scalar metrics reported per seed.

    Parameters
    ----------
    trajectory : dict of str to numpy.ndarray
        Output of ``run_pegasos_qka`` or ``run_dual_alignment``.
    rolling_window : int
        Window of the rolling training accuracy (50 in Fig. 3, 150 in Fig. 4).

    Returns
    -------
    dict
        JSON-serializable metrics. Entries that cannot be computed (a target
        accuracy never reached, no test split) are ``None``.
    """
    theta = trajectory["theta"]
    tracking_error = theta_distance(theta, trajectory["structure"])
    tracking_error_mod_pi = theta_distance(theta, trajectory["structure"], math.pi)
    kernel_evaluations = trajectory["training_kernel_evaluations"]
    summary = {
        "final_theta": float(theta[-1]),
        "final_theta_error": float(tracking_error[-1]),
        "mean_tracking_error": float(tracking_error.mean()),
        "mean_tracking_error_second_half": float(
            tracking_error[len(theta) // 2 :].mean()
        ),
        # Same errors with theta folded modulo pi, the paper's plot convention.
        "final_theta_error_mod_pi": float(tracking_error_mod_pi[-1]),
        "mean_tracking_error_mod_pi": float(tracking_error_mod_pi.mean()),
        "training_kernel_evaluations": int(kernel_evaluations[-1]),
    }
    if "correct" in trajectory:
        rolling_accuracy = rolling_mean(trajectory["correct"], rolling_window)
        full_windows = rolling_accuracy[rolling_window - 1 :]
        summary.update(
            {
                "training_accuracy": float(trajectory["correct"].mean()),
                "final_rolling_accuracy": float(rolling_accuracy[-1]),
                "min_rolling_accuracy": (
                    float(full_windows.min()) if len(full_windows) else None
                ),
                "support_fraction": float(trajectory["margin_violated"].mean()),
            }
        )
    evaluation_steps = trajectory["evaluation_steps"]
    for split_name in ("test", "validation"):
        accuracies = trajectory.get(f"{split_name}_accuracy")
        if accuracies is None or len(accuracies) == 0:
            continue
        summary[f"final_{split_name}_accuracy"] = float(accuracies[-1])
        summary[f"mean_{split_name}_accuracy"] = float(np.mean(accuracies))
        summary[f"min_{split_name}_accuracy"] = float(np.min(accuracies))
    test_accuracies = trajectory.get("test_accuracy")
    if test_accuracies is not None and len(test_accuracies):
        for target in TEST_ACCURACY_TARGETS:
            suffix = f"test_accuracy_{round(target * 100)}"
            reached = np.flatnonzero(test_accuracies >= target)
            if len(reached) == 0:
                summary[f"steps_to_{suffix}"] = None
                summary[f"kernel_evaluations_to_{suffix}"] = None
                continue
            first_step = int(evaluation_steps[reached[0]])
            summary[f"steps_to_{suffix}"] = first_step
            summary[f"kernel_evaluations_to_{suffix}"] = int(
                kernel_evaluations[first_step - 1]
            )
    return summary


def aggregate_over_seeds(per_seed: list[dict]) -> dict:
    """Return mean, sample standard deviation and count of each numeric metric.

    Parameters
    ----------
    per_seed : list of dict
        One metrics dictionary per seed.

    Returns
    -------
    dict
        ``{metric: {"mean": float, "std": float, "count": int}}``. ``count`` is
        the number of seeds where the metric is defined; ``std`` is 0 for a
        single seed. Metrics defined for no seed are omitted.
    """
    aggregates = {}
    metric_names = sorted({name for metrics in per_seed for name in metrics})
    for name in metric_names:
        if name == "seed":
            continue
        values = [
            metrics[name]
            for metrics in per_seed
            if isinstance(metrics.get(name), (int, float))
            and not isinstance(metrics.get(name), bool)
        ]
        if not values:
            continue
        aggregates[name] = {
            "mean": float(np.mean(values)),
            "std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
            "count": len(values),
        }
    return aggregates
