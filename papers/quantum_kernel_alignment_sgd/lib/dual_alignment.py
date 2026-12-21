"""Nested dual quantum kernel alignment (Glick et al., arXiv:2105.03406).

This is the method the paper claims to outperform but does not run. The outer
loop minimizes over ``theta`` the optimum of the dual SVM objective

    F(theta) = max_a  sum_i a_i - 1/2 sum_ij a_i a_j y_i y_j k_theta(x_i, x_j)

with SPSA; every evaluation of ``F`` estimates a full training kernel matrix and
solves the dual problem. It is an added baseline of this reproduction.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass

import numpy as np
from sklearn.svm import SVC

from .data import DataSplit
from .kernels import FidelityKernel

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class DualAlignmentSettings:
    """Settings of one nested dual alignment run.

    Attributes
    ----------
    regularization_c : float
        Box constraint of the dual SVM.
    num_iterations : int
        Number of SPSA iterations on ``theta``.
    initial_theta : float
        Starting value of the kernel parameter.
    spsa_learning_rate : float
        SPSA step size.
    spsa_perturbation : float
        SPSA finite-difference half-width.
    evaluate_every : int
        Fit and score a model every this many iterations (and at the end).
    """

    regularization_c: float
    num_iterations: int
    initial_theta: float
    spsa_learning_rate: float
    spsa_perturbation: float
    evaluate_every: int


def _dual_optimum(gram: np.ndarray, labels: np.ndarray, regularization_c: float):
    """Solve the dual SVM and return ``(F, fitted SVC)``."""
    dual_svc = SVC(kernel="precomputed", C=regularization_c)
    dual_svc.fit(gram, labels)
    # sklearn stores a_i y_i for the support vectors.
    signed_alphas = dual_svc.dual_coef_.flatten()
    support_gram = gram[np.ix_(dual_svc.support_, dual_svc.support_)]
    objective = np.abs(signed_alphas).sum() - 0.5 * (
        signed_alphas @ support_gram @ signed_alphas
    )
    return float(objective), dual_svc


def run_dual_alignment(
    kernel: FidelityKernel,
    settings: DualAlignmentSettings,
    train: DataSplit,
    evaluation_splits: dict[str, DataSplit],
    spsa_rng: np.random.Generator,
    log_every_steps: int,
    run_label: str,
) -> dict[str, np.ndarray]:
    """Run nested dual kernel alignment on stationary data.

    Parameters
    ----------
    kernel : FidelityKernel
        Kernel evaluator; all samples use the stationary structure ``pi/2``,
        so the ``Ry`` angle equals ``theta``.
    settings : DualAlignmentSettings
        Algorithm settings.
    train : DataSplit
        Training rows of the dual problem.
    evaluation_splits : dict of str to DataSplit
        Non-empty splits scored every ``settings.evaluate_every`` iterations.
    spsa_rng : numpy.random.Generator
        Generator of the SPSA signs.
    log_every_steps : int
        Progress is logged at ``INFO`` every this many iterations.
    run_label : str
        Text identifying the variant and seed in log records.

    Returns
    -------
    dict of str to numpy.ndarray
        Per-iteration ``theta``, ``structure`` (constant ``pi/2``) and
        cumulative ``training_kernel_evaluations``, plus ``evaluation_steps``
        and one ``<split>_accuracy`` array per evaluation split. The kernel
        matrix of each scored model counts as training cost, because the dual
        method needs it to produce a classifier.
    """

    def train_gram(theta: float) -> np.ndarray:
        return kernel.gram(train.features, np.full(len(train), theta), "training")

    num_iterations = settings.num_iterations
    trajectory = {
        "theta": np.empty(num_iterations),
        "structure": np.full(num_iterations, math.pi / 2),
        "training_kernel_evaluations": np.empty(num_iterations, dtype=np.int64),
    }
    evaluation_steps: list[int] = []
    accuracies: dict[str, list[float]] = {name: [] for name in evaluation_splits}
    theta = settings.initial_theta

    for iteration_index in range(num_iterations):
        direction = float(spsa_rng.choice((-1.0, 1.0)))
        shift = settings.spsa_perturbation * direction
        objective_plus, _ = _dual_optimum(
            train_gram(theta + shift), train.labels, settings.regularization_c
        )
        objective_minus, _ = _dual_optimum(
            train_gram(theta - shift), train.labels, settings.regularization_c
        )
        gradient = (objective_plus - objective_minus) / (2 * settings.spsa_perturbation)
        theta = theta - settings.spsa_learning_rate * gradient * direction
        iteration_number = iteration_index + 1
        is_last_iteration = iteration_number == num_iterations

        if iteration_number % settings.evaluate_every == 0 or is_last_iteration:
            _, dual_svc = _dual_optimum(
                train_gram(theta), train.labels, settings.regularization_c
            )
            evaluation_steps.append(iteration_number)
            for name, split in evaluation_splits.items():
                cross_kernel = kernel.evaluate(
                    split.features,
                    np.full(len(split), theta),
                    train.features,
                    np.full(len(train), theta),
                    "evaluation",
                )
                accuracies[name].append(
                    float(np.mean(dual_svc.predict(cross_kernel) == split.labels))
                )
        trajectory["theta"][iteration_index] = theta
        trajectory["training_kernel_evaluations"][iteration_index] = kernel.evaluations[
            "training"
        ]
        if iteration_number % log_every_steps == 0 or is_last_iteration:
            logger.info(
                "TRAIN_CHECKPOINT_COMPLETED | %s | iteration=%d/%d | theta=%.6f | "
                "dual_objective_plus=%.6f | kernel_evaluations=%d",
                run_label,
                iteration_number,
                num_iterations,
                theta,
                objective_plus,
                kernel.evaluations["training"],
            )

    trajectory["evaluation_steps"] = np.asarray(evaluation_steps, dtype=np.int64)
    for name, values in accuracies.items():
        trajectory[f"{name}_accuracy"] = np.asarray(values)
    return trajectory
