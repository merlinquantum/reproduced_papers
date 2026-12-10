"""Variable-shot random-subspace optimizer (Methods, "Ansatz and optimization method").

Paper-described procedure (explicit):
- all parameters randomly initialized;
- each iteration solves ``min_s C(theta + A s)`` with ``A`` a random isometry
  and ``s`` in R^d, d = 10;
- the cost is estimated with a number of shots that starts at 10 and grows by
  a factor 3/2 whenever the optimization "reaches a plateau", up to 1e5 shots
  per evaluation, or until a termination condition on C is met.

Unspecified in the paper, chosen here (README, implementation choices):
- inner solver (scipy COBYLA, Nelder-Mead or Powell) and its evaluation budget
  and initial step;
- ``A`` is the Q factor of a P x d Gaussian matrix, redrawn every iteration;
- "plateau" = no new best estimated cost for ``patience`` consecutive
  iterations; the record is reset after each shot increase;
- the run stops when the exact cost reaches ``target_exact_cost``, when a
  plateau is detected at the shot cap, or at ``max_iterations``.
- every inner evaluation draws fresh shots; the iterate moves to the best
  evaluated point of the iteration (``s = 0`` is always evaluated first, so
  the step can be null).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy.optimize import minimize

INNER_SOLVERS = ("cobyla", "nelder-mead", "powell")


@dataclass(frozen=True)
class OptimizerSettings:
    """Settings of the variable-shot subspace optimizer.

    Attributes
    ----------
    subspace_dim : int
        Dimension ``d`` of the random subspace (paper: 10).
    inner_solver : str
        One of ``INNER_SOLVERS``.
    inner_max_evals : int
        Cost evaluations per iteration, including the ``s = 0`` reference.
    inner_step : float
        Initial step of the inner solver in the subspace (radians).
    initial_shots : int
        Shots per evaluation at the start (paper: 10).
    shot_growth : float
        Multiplicative shot increase on a plateau (paper: 1.5).
    max_shots : int
        Shot cap per evaluation (paper: 1e5).
    patience : int
        Iterations without a new best estimate that define a plateau.
    max_iterations : int
        Hard iteration cap.
    target_exact_cost : float
        Stop when the exact cost of the iterate is at or below this value.
    """

    subspace_dim: int
    inner_solver: str
    inner_max_evals: int
    inner_step: float
    initial_shots: int
    shot_growth: float
    max_shots: int
    patience: int
    max_iterations: int
    target_exact_cost: float

    @classmethod
    def from_config(cls, section: dict) -> OptimizerSettings:
        """Build settings from the ``optimizer`` config section (all keys required)."""
        settings = cls(
            subspace_dim=int(section["subspace_dim"]),
            inner_solver=str(section["inner_solver"]).lower(),
            inner_max_evals=int(section["inner_max_evals"]),
            inner_step=float(section["inner_step"]),
            initial_shots=int(section["initial_shots"]),
            shot_growth=float(section["shot_growth"]),
            max_shots=int(section["max_shots"]),
            patience=int(section["patience"]),
            max_iterations=int(section["max_iterations"]),
            target_exact_cost=float(section["target_exact_cost"]),
        )
        if settings.inner_solver not in INNER_SOLVERS:
            raise ValueError(f"inner_solver must be one of {INNER_SOLVERS}")
        if settings.inner_max_evals < settings.subspace_dim + 2:
            raise ValueError("inner_max_evals must exceed subspace_dim + 1")
        if settings.shot_growth <= 1.0 or settings.initial_shots < 1:
            raise ValueError("shot_growth must be > 1 and initial_shots >= 1")
        return settings


@dataclass
class IterationRecord:
    """Per-iteration optimizer state reported to the callback."""

    iteration: int
    shots_per_evaluation: int
    next_shots_per_evaluation: int
    evaluations: int
    cumulative_shots: int
    cumulative_evaluations: int
    estimated_cost: float
    step_norm: float
    shot_increased: bool


class _BudgetExhaustedError(Exception):
    """Raised inside the objective to stop the inner solver at its budget."""


def _random_isometry(
    n_parameters: int, dimension: int, rng: np.random.Generator
) -> np.ndarray:
    gaussian = rng.standard_normal((n_parameters, dimension))
    q, _ = np.linalg.qr(gaussian)
    return q


def _budgeted_subspace_objective(
    estimate_cost: Callable[[np.ndarray, int], float],
    parameters: np.ndarray,
    isometry: np.ndarray,
    shots: int,
    max_evaluations: int,
    evaluated: list[tuple[float, np.ndarray]],
) -> Callable[[np.ndarray], float]:
    """Objective ``s -> C_est(theta + A s)`` that records every evaluation.

    Raises ``_BudgetExhaustedError`` once ``max_evaluations`` estimates were
    drawn, so the inner solver cannot exceed the per-iteration shot budget.
    """

    def objective(coefficients: np.ndarray) -> float:
        if len(evaluated) >= max_evaluations:
            raise _BudgetExhaustedError
        value = estimate_cost(parameters + isometry @ coefficients, shots)
        evaluated.append((value, np.array(coefficients, dtype=float)))
        return value

    return objective


def _run_inner_solver(objective, dimension: int, settings: OptimizerSettings) -> None:
    start = np.zeros(dimension)
    if settings.inner_solver == "cobyla":
        minimize(
            objective,
            start,
            method="COBYLA",
            options={
                "maxiter": settings.inner_max_evals,
                "rhobeg": settings.inner_step,
            },
        )
    elif settings.inner_solver == "nelder-mead":
        simplex = np.vstack([start, settings.inner_step * np.eye(dimension)])
        minimize(
            objective,
            start,
            method="Nelder-Mead",
            options={"maxfev": settings.inner_max_evals, "initial_simplex": simplex},
        )
    else:
        minimize(
            objective,
            start,
            method="Powell",
            options={
                "maxfev": settings.inner_max_evals,
                "direc": settings.inner_step * np.eye(dimension),
            },
        )


def run_variable_shot_subspace_search(
    initial_parameters: np.ndarray,
    estimate_cost: Callable[[np.ndarray, int], float],
    exact_cost: Callable[[np.ndarray], float],
    settings: OptimizerSettings,
    rng: np.random.Generator,
    on_iteration: Callable[[IterationRecord, np.ndarray], None],
) -> dict:
    """Minimize a shot-noisy cost with the paper's subspace search.

    Parameters
    ----------
    initial_parameters : numpy.ndarray
        Starting point (random initialization done by the caller).
    estimate_cost : callable
        ``estimate_cost(parameters, shots) -> float`` with fresh shots per call.
    exact_cost : callable
        ``exact_cost(parameters) -> float``; used only for the termination
        test (simulation convenience, R6), never for search decisions.
    settings : OptimizerSettings
        Optimizer settings.
    rng : numpy.random.Generator
        Source of the random isometries.
    on_iteration : callable
        ``on_iteration(record, parameters)`` after every iteration.

    Returns
    -------
    dict
        ``parameters``, ``iterations``, ``stop_reason``, ``cumulative_shots``,
        ``cumulative_evaluations`` and final ``shots_per_evaluation``.
    """
    parameters = np.array(initial_parameters, dtype=float)
    n_parameters = parameters.size
    shot_level = float(settings.initial_shots)
    shots = settings.initial_shots
    best_record = math.inf
    iterations_since_record = 0
    cumulative_shots = 0
    cumulative_evaluations = 0
    stop_reason = "max_iterations"
    iteration = 0
    for iteration in range(1, settings.max_iterations + 1):
        isometry = _random_isometry(n_parameters, settings.subspace_dim, rng)
        evaluated: list[tuple[float, np.ndarray]] = []
        objective = _budgeted_subspace_objective(
            estimate_cost,
            parameters,
            isometry,
            shots,
            settings.inner_max_evals,
            evaluated,
        )
        objective(np.zeros(settings.subspace_dim))
        try:
            _run_inner_solver(objective, settings.subspace_dim, settings)
        except _BudgetExhaustedError:
            pass
        best_value, best_coefficients = min(evaluated, key=lambda item: item[0])
        parameters = parameters + isometry @ best_coefficients
        shots_used = shots
        cumulative_shots += shots * len(evaluated)
        cumulative_evaluations += len(evaluated)

        if best_value < best_record:
            best_record = best_value
            iterations_since_record = 0
        else:
            iterations_since_record += 1

        plateau = iterations_since_record >= settings.patience
        shot_increased = False
        if plateau and shots < settings.max_shots:
            shot_level *= settings.shot_growth
            shots = min(settings.max_shots, int(round(shot_level)))
            best_record = math.inf
            iterations_since_record = 0
            shot_increased = True

        on_iteration(
            IterationRecord(
                iteration=iteration,
                shots_per_evaluation=shots_used,
                next_shots_per_evaluation=shots,
                evaluations=len(evaluated),
                cumulative_shots=cumulative_shots,
                cumulative_evaluations=cumulative_evaluations,
                estimated_cost=best_value,
                step_norm=float(np.linalg.norm(best_coefficients)),
                shot_increased=shot_increased,
            ),
            parameters,
        )
        if exact_cost(parameters) <= settings.target_exact_cost:
            stop_reason = "target_exact_cost"
            break
        if plateau and not shot_increased:
            stop_reason = "plateau_at_max_shots"
            break
    return {
        "parameters": parameters,
        "iterations": iteration,
        "stop_reason": stop_reason,
        "cumulative_shots": cumulative_shots,
        "cumulative_evaluations": cumulative_evaluations,
        "shots_per_evaluation": shots,
    }
