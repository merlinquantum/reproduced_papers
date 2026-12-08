"""Optimizers for QCBM training: Adam, L-BFGS-B, CMA-ES and SPSA.

All optimizers report every natural iteration through ``on_step(step, record)`` where
``record`` holds the exact and sampled loss at the current parameters and the
cumulative number of measurements. The loop never evaluates the loss twice for the
same iteration when the gradient evaluation already provides it.

Iteration semantics: one Adam step, one L-BFGS-B iteration, one CMA-ES generation
(population evaluations) or one SPSA step (two evaluations).
"""

from __future__ import annotations

from typing import Callable

import numpy as np
from scipy.optimize import minimize

from .objective import QcbmObjective

StepCallback = Callable[[int, dict], None]


def _record(loss_exact: float, loss_sampled: float | None, measurements: int) -> dict:
    return {
        "loss_exact": loss_exact,
        "loss_sampled": loss_sampled,
        "measurements": measurements,
    }


def run_adam(
    objective: QcbmObjective,
    theta0: np.ndarray,
    training_cfg: dict,
    on_step: StepCallback,
) -> np.ndarray:
    """Adam with the parameter-shift (or exact) gradient.

    The step ``k`` record holds the loss at the parameters *before* the update of that
    step. Adam moment constants default to ``beta1 = 0.9``, ``beta2 = 0.999``,
    ``epsilon = 1e-8``; the paper gives only the learning rate (recorded assumption).
    """
    settings = training_cfg["adam"]
    beta1, beta2, epsilon = settings["beta1"], settings["beta2"], settings["epsilon"]
    learning_rate = training_cfg["learning_rate"]
    theta = theta0.copy()
    first_moment = np.zeros_like(theta)
    second_moment = np.zeros_like(theta)
    measurements = 0
    for step in range(1, training_cfg["max_steps"] + 1):
        evaluation = objective.evaluate(theta)
        measurements += evaluation.measurements
        on_step(
            step, _record(evaluation.loss_exact, evaluation.loss_sampled, measurements)
        )
        first_moment = beta1 * first_moment + (1 - beta1) * evaluation.gradient
        second_moment = beta2 * second_moment + (1 - beta2) * evaluation.gradient**2
        corrected_first = first_moment / (1 - beta1**step)
        corrected_second = second_moment / (1 - beta2**step)
        theta = theta - learning_rate * corrected_first / (
            np.sqrt(corrected_second) + epsilon
        )
    return theta


def run_lbfgsb(
    objective: QcbmObjective,
    theta0: np.ndarray,
    training_cfg: dict,
    on_step: StepCallback,
) -> np.ndarray:
    """L-BFGS-B with the exact gradient (paper: not noise tolerant, used at ``N = infinity``).

    Raises
    ------
    ValueError
        If the objective uses finite measurement noise.
    """
    if objective.measurement_batch_size is not None:
        raise ValueError(
            "L-BFGS-B is only run with the exact gradient (measurement_batch_size = 0)"
        )
    settings = training_cfg["lbfgsb"]
    iteration = {"count": 0}

    def fun(theta: np.ndarray):
        evaluation = objective.autograd_evaluation(theta)
        return evaluation.loss_exact, evaluation.gradient

    def callback(theta: np.ndarray) -> None:
        iteration["count"] += 1
        on_step(iteration["count"], _record(objective.exact_loss(theta), None, 0))

    result = minimize(
        fun,
        theta0,
        jac=True,
        method="L-BFGS-B",
        callback=callback,
        options={
            "maxiter": training_cfg["max_steps"],
            "gtol": settings["gtol"],
            "ftol": settings["ftol"],
        },
    )
    return result.x


def run_cmaes(
    objective: QcbmObjective,
    theta0: np.ndarray,
    training_cfg: dict,
    on_step: StepCallback,
    seed: int,
) -> np.ndarray:
    """CMA-ES (gradient free) on the sampled loss with the paper's population size.

    The loss of each of the ``population`` candidates is measured with ``N`` samples. The
    reported parameters are the distribution mean (``xfavorite``) after each generation.
    The paper gives the population (50) and number of steps (10^4) only; the initial
    step size is a recorded assumption.
    """
    import cma

    settings = training_cfg["cmaes"]
    strategy = cma.CMAEvolutionStrategy(
        theta0,
        settings["initial_sigma"],
        {
            "popsize": settings["population_size"],
            "seed": seed + 1,
            "verbose": -9,
            "tolx": 0,
            "tolfun": 0,
            "tolfunhist": 0,
            "tolstagnation": 10**9,
        },
    )
    measurements = 0
    for generation in range(1, training_cfg["max_steps"] + 1):
        candidates = np.asarray(strategy.ask())
        losses, spent = objective.sampled_losses(candidates)
        measurements += spent
        strategy.tell(candidates, losses.tolist())
        mean = np.asarray(strategy.mean)
        on_step(
            generation,
            _record(
                objective.exact_loss(mean),
                float(np.min(losses)) if spent else None,
                measurements,
            ),
        )
    return np.asarray(strategy.mean)


def run_spsa(
    objective: QcbmObjective,
    theta0: np.ndarray,
    training_cfg: dict,
    on_step: StepCallback,
    rng: np.random.Generator,
) -> np.ndarray:
    """SPSA (gradient free, two loss evaluations per step) as an additional baseline.

    Gain sequences follow Spall: ``a_k = a / (k + A)^alpha`` and ``c_k = c / k^gamma`` with
    ``a`` the learning rate, ``c`` the perturbation and ``A`` a fraction of ``max_steps``.
    """
    settings = training_cfg["spsa"]
    stability = settings["stability_fraction"] * training_cfg["max_steps"]
    theta = theta0.copy()
    measurements = 0
    for step in range(1, training_cfg["max_steps"] + 1):
        gain = training_cfg["learning_rate"] / (step + stability) ** settings["alpha"]
        perturbation = settings["perturbation"] / step ** settings["gamma"]
        direction = rng.choice([-1.0, 1.0], size=theta.shape)
        losses, spent = objective.sampled_losses(
            np.stack(
                [theta + perturbation * direction, theta - perturbation * direction]
            )
        )
        measurements += spent
        gradient_estimate = (losses[0] - losses[1]) / (2.0 * perturbation) * direction
        theta = theta - gain * gradient_estimate
        on_step(
            step,
            _record(
                objective.exact_loss(theta),
                float(losses.mean()) if spent else None,
                measurements,
            ),
        )
    return theta


def run_optimizer(
    objective: QcbmObjective,
    theta0: np.ndarray,
    training_cfg: dict,
    on_step: StepCallback,
    seed: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Dispatch on ``training.optimizer``.

    Raises
    ------
    ValueError
        If the optimizer name is unknown.
    """
    name = training_cfg["optimizer"]
    if name == "adam":
        return run_adam(objective, theta0, training_cfg, on_step)
    if name == "lbfgsb":
        return run_lbfgsb(objective, theta0, training_cfg, on_step)
    if name == "cmaes":
        return run_cmaes(objective, theta0, training_cfg, on_step, seed)
    if name == "spsa":
        return run_spsa(objective, theta0, training_cfg, on_step, rng)
    raise ValueError(f"Unknown optimizer {name!r}")
