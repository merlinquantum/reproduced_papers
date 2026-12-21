"""Phase 4 MerLin adaptation experiments P1 and P2 (README, Photonic Assessment and MerLin Extension).

- ``photonic_variance`` (P1): exact gradient variances of the global and local
  photonic costs over random phases, vs photon number and mesh depth; the
  photonic analogue of E6 (claims C1-C4, C6, C9).
- ``photonic_training`` (P2): finite-shot training of one photonic cost with
  the Phase 3 variable-shot subspace optimizer; the photonic analogue of
  Fig. 5 (claim C7).

Both are adaptations, labelled as such in their metrics (``"adaptation":
"merlin"``), and reuse the original runner, logging, statistics and optimizer.
"""

from __future__ import annotations

import logging
import math
import time

import numpy as np
import torch

from .experiments import (
    ExperimentResult,
    RunContext,
    _first_crossing,
    _int_list,
    _write_rows,
)
from .optimizer import (
    IterationRecord,
    OptimizerSettings,
    run_variable_shot_subspace_search,
)
from .photonic_merlin import (
    PhotonicCostModel,
    bootstrap_relative_standard_error,
    central_cell,
    resolve_depth,
    sample_cost_gradients,
)
from .statistics import fit_log_linear, fit_log_log, summarize_gradients

logger = logging.getLogger(__name__)

PHOTONIC_DATASET = {
    "name": "random_mesh_phases (generated; no external data)",
    "splits": ["none"],
    "preprocessing": "none",
    "subset": "full",
}
PHOTONIC_TRAINING_DATASET = {
    "name": "photon_return_task (target = input pattern [1,0]*n; generated)",
    "splits": ["train"],
    "preprocessing": "none",
    "subset": "full",
}
# Predeclared in the Phase 4 plan.
UNRELIABLE_RELATIVE_STANDARD_ERROR = 0.5
EXPONENTIAL_MIN_R_SQUARED = 0.95


def _hardware_fields(model: PhotonicCostModel) -> dict:
    """Hardware-aware fields required by the Phase 4 reporting contract."""
    return {
        "computation_space": model.computation_space.upper(),
        "detector_model": "threshold (exact click marginals from the photon-number distribution)"
        if model.computation_space == "fock"
        else "threshold, postselected on n clicks (MerLin UNBUNCHED)",
        "n_photons": model.n_photons,
        "n_modes": model.n_modes,
        "input_state": model.input_state,
        "encoding": "none (all mesh phases are circuit parameters)",
        "measurement_strategy": f"MeasurementStrategy.probs(computation_space={model.computation_space.upper()})",
        "postselection": "none"
        if model.computation_space == "fock"
        else "collision-free outcomes",
        "simulator": "MerLin CPU simulator, exact (shots=0), float64",
    }


def _recorded_parameters(model: PhotonicCostModel) -> dict[str, int]:
    """Parameters whose variance is reported individually (Phase 4 plan)."""
    first_edge = next(
        cell for cell in model.cells if cell.column == 0 and cell.first_mode == 0
    )
    first_centre = central_cell(model.cells, 0, model.n_modes)
    last_centre = central_cell(model.cells, model.depth - 1, model.n_modes)
    return {
        "first_edge_theta": first_edge.theta_index,
        "first_centre_theta": first_centre.theta_index,
        "last_centre_theta": last_centre.theta_index,
    }


def _variance_fit(rows: list[dict], key: str) -> dict | None:
    """Exponential and power-law fits of ``rows[key]`` vs photon number over reliable points."""
    reliable = [
        row
        for row in rows
        if row[f"{key}_relative_se"] <= UNRELIABLE_RELATIVE_STANDARD_ERROR
        and row[f"{key}_variance"] > 0
    ]
    if len(reliable) < 3:
        return None
    photons = np.array([row["n_photons"] for row in reliable], float)
    variances = np.array([row[f"{key}_variance"] for row in reliable], float)
    exponential = fit_log_linear(photons, variances)
    power_law = fit_log_log(photons, variances)
    return {
        "points": len(reliable),
        "n_photons": photons.astype(int).tolist(),
        "exponential": exponential,
        "power_law": power_law,
        "exponential_decay_detected": exponential["r_squared"]
        >= EXPONENTIAL_MIN_R_SQUARED
        and exponential["r_squared"] > power_law["r_squared"],
        "polynomial": power_law["r_squared"] > exponential["r_squared"],
    }


def run_photonic_variance(cfg: dict, context: RunContext) -> ExperimentResult:
    """P1: exact Var dC_G and Var dC_L on the photonic mesh vs photons and depth."""
    section = cfg["photonic_variance"]
    photon_counts = _int_list(section["n_photons"], "photonic_variance.n_photons")
    depth_rules = list(section["depths"])
    computation_space = str(section["computation_space"])
    samples = int(section["samples"])
    batch_size = int(section["batch_size"])
    n_bootstrap = int(section["bootstrap"])
    grid = [(n, rule) for n in photon_counts for rule in depth_rules]
    logger.info(
        "DATASET_READY | dataset=%s | adaptation=merlin | computation_space=%s | grid=%s | samples=%d",
        PHOTONIC_DATASET["name"],
        computation_space,
        grid,
        samples,
    )
    rows: list[dict] = []
    hardware: dict = {}
    for index, (n_photons, depth_rule) in enumerate(grid, start=1):
        depth = resolve_depth(depth_rule, 2 * n_photons)
        started = time.perf_counter()
        model = PhotonicCostModel(n_photons, depth, computation_space)
        hardware = _hardware_fields(model)
        recorded = _recorded_parameters(model)
        logger.info(
            "EVALUATION_STARTED | experiment=photonic_variance | n_photons=%d | modes=%d | "
            "depth_rule=%s | depth=%d | parameters=%d | outcomes=%d | space=%s | recorded=%s",
            n_photons,
            model.n_modes,
            depth_rule,
            depth,
            model.n_parameters,
            len(model.output_keys),
            computation_space,
            recorded,
        )
        sampled = sample_cost_gradients(model, samples, batch_size, context.rng)
        theta_indices = [cell.theta_index for cell in model.cells]
        phase_indices = [cell.phase_index for cell in model.cells]
        global_costs, local_costs = sampled["global"], sampled["local"]
        violations = int(
            np.sum(
                (local_costs > global_costs + 1e-12)
                | (global_costs > n_photons * local_costs + 1e-12)
            )
        )
        row = {
            "n_photons": n_photons,
            "n_modes": model.n_modes,
            "depth_rule": str(depth_rule),
            "depth": depth,
            "computation_space": computation_space,
            "input_state": "".join(map(str, model.input_state)),
            "n_parameters": model.n_parameters,
            "samples": samples,
            "mean_global_cost": float(global_costs.mean()),
            "mean_local_cost": float(local_costs.mean()),
            "fraction_global_cost_le_0.5": float(np.mean(global_costs <= 0.5)),
            "mean_mean_photon_local_cost": float(sampled["mean_photon_local"].mean()),
            "mean_collision_free_probability": float(
                sampled["collision_free_probability"].mean()
            ),
            "faithfulness_violations": violations,
        }
        for cost in ("global", "local"):
            gradients = sampled[f"{cost}_gradients"]
            for name, parameter_index in recorded.items():
                key = f"{cost}_{name}"
                stats = summarize_gradients(
                    gradients[:, parameter_index], context.rng, n_bootstrap
                )
                row.update({f"{key}_{stat}": value for stat, value in stats.items()})
                row[f"{key}_relative_se"] = bootstrap_relative_standard_error(
                    gradients[:, parameter_index], context.rng, n_bootstrap
                )
                row[f"{key}_mean_z"] = (
                    stats["mean"] / stats["mean_standard_error"]
                    if stats["mean_standard_error"] > 0
                    else 0.0
                )
            per_parameter_variance = gradients.var(axis=0, ddof=1)
            row[f"{cost}_mean_theta_variance"] = float(
                per_parameter_variance[theta_indices].mean()
            )
            row[f"{cost}_mean_phase_variance"] = float(
                per_parameter_variance[phase_indices].mean()
            )
            # The mean over angles is flagged by its least reliable member.
            row[f"{cost}_mean_theta_relative_se"] = max(
                bootstrap_relative_standard_error(
                    gradients[:, i], context.rng, n_bootstrap
                )
                for i in theta_indices
            )
        row["seconds"] = time.perf_counter() - started
        rows.append(row)
        logger.info(
            "EVALUATION_COMPLETED | experiment=photonic_variance | n_photons=%d | depth=%d | "
            "var_global(first_centre)=%.4e (rel_se=%.2f) | var_local(first_centre)=%.4e (rel_se=%.2f) | "
            "mean_theta_var_global=%.4e | mean_theta_var_local=%.4e | <C_G>=%.4f | <C_L>=%.4f | "
            "P(collision-free)=%.4f | faithfulness_violations=%d | seconds=%.1f",
            n_photons,
            depth,
            row["global_first_centre_theta_variance"],
            row["global_first_centre_theta_relative_se"],
            row["local_first_centre_theta_variance"],
            row["local_first_centre_theta_relative_se"],
            row["global_mean_theta_variance"],
            row["local_mean_theta_variance"],
            row["mean_global_cost"],
            row["mean_local_cost"],
            row["mean_collision_free_probability"],
            violations,
            row["seconds"],
        )
        context.report_progress(index, len(grid), "grid_points")
    _write_rows(context.run_dir / "photonic_variance.csv", rows)
    fits: dict[str, dict] = {}
    for depth_rule in [str(rule) for rule in depth_rules]:
        selected = [row for row in rows if row["depth_rule"] == depth_rule]
        for cost in ("global", "local"):
            for name in (
                "first_edge_theta",
                "first_centre_theta",
                "last_centre_theta",
                "mean_theta",
            ):
                fit = _variance_fit(selected, f"{cost}_{name}")
                if fit is not None:
                    fits[f"depth_{depth_rule}_{cost}_{name}"] = fit
    return ExperimentResult(
        metrics={
            "experiment": "photonic_variance",
            "adaptation": "merlin",
            # Per-point photon number, modes and input state are in the rows.
            "hardware": {
                key: value
                for key, value in hardware.items()
                if key not in ("n_photons", "n_modes", "input_state")
            },
            "rows": rows,
            "fits": fits,
            "total_faithfulness_violations": int(
                sum(row["faithfulness_violations"] for row in rows)
            ),
        },
        dataset=PHOTONIC_DATASET,
        artifacts={"table": "photonic_variance.csv"},
    )


def run_photonic_training(cfg: dict, context: RunContext) -> ExperimentResult:
    """P2: finite-shot training of the global or local photonic cost (Fig. 5 analogue)."""
    section = cfg["photonic_training"]
    cost = str(section["cost"])
    if cost not in ("global", "local"):
        raise ValueError(
            f"photonic_training.cost must be 'global' or 'local', got {cost!r}"
        )
    n_photons = int(section["n_photons"])
    depth = resolve_depth(section["depth"], 2 * n_photons)
    if str(section["computation_space"]) != "fock":
        raise ValueError(
            "photonic_training.computation_space must be 'fock' (no postselection)"
        )
    settings = OptimizerSettings.from_config(cfg["optimizer"])
    thresholds = [float(t) for t in cfg["training_report"]["cost_thresholds"]]
    model = PhotonicCostModel(n_photons, depth, "fock")
    if model.n_parameters < settings.subspace_dim:
        raise ValueError(
            f"Mesh has {model.n_parameters} phases < subspace_dim {settings.subspace_dim}; "
            "the Phase 4 plan uses n_photons >= 3 at depth 2"
        )
    hardware = _hardware_fields(model)
    hardware["simulator"] = (
        "MerLin CPU simulator; shots sampled from the exact distribution"
    )
    logger.info(
        "DATASET_READY | dataset=%s | adaptation=merlin | n_photons=%d | modes=%d | depth=%d | target=%s",
        PHOTONIC_TRAINING_DATASET["name"],
        n_photons,
        model.n_modes,
        depth,
        model.input_state,
    )
    initial = context.rng.uniform(0.0, 2.0 * math.pi, size=model.n_parameters)
    initial_costs = model.exact_costs(initial)
    logger.info(
        "EVALUATION_COMPLETED | split=initial | exact_C_G=%.6e | exact_C_L=%.6e",
        initial_costs["global"],
        initial_costs["local"],
    )
    logger.info(
        "TRAINING_STARTED | cost=%s | n_photons=%d | depth=%d | parameters=%d | space=fock | optimizer=%s",
        cost,
        n_photons,
        depth,
        model.n_parameters,
        settings,
    )
    records: list[dict] = []

    def on_iteration(record: IterationRecord, parameters: np.ndarray) -> None:
        exact = model.exact_costs(parameters)
        records.append(
            {
                "iteration": record.iteration,
                "shots_per_evaluation": record.shots_per_evaluation,
                "evaluations": record.evaluations,
                "cumulative_shots": record.cumulative_shots,
                "cumulative_evaluations": record.cumulative_evaluations,
                "estimated_cost": record.estimated_cost,
                "exact_global_cost": exact["global"],
                "exact_local_cost": exact["local"],
                "exact_training_cost": exact[cost],
                "step_norm": record.step_norm,
                "shot_increased": record.shot_increased,
            }
        )
        logger.info(
            "TRAIN_ITERATION_COMPLETED | iteration=%d/%d | shots=%d | cumulative_shots=%d | "
            "estimate=%.6e | exact_C_G=%.6e | exact_C_L=%.6e%s",
            record.iteration,
            settings.max_iterations,
            record.shots_per_evaluation,
            record.cumulative_shots,
            record.estimated_cost,
            exact["global"],
            exact["local"],
            f" | shots_increased_to={record.next_shots_per_evaluation}"
            if record.shot_increased
            else "",
        )
        context.report_progress(record.iteration, settings.max_iterations, "iterations")

    started = time.perf_counter()
    with torch.no_grad():
        result = run_variable_shot_subspace_search(
            initial_parameters=initial,
            estimate_cost=lambda theta, shots: model.estimate_cost(
                theta, cost, shots, context.rng
            ),
            exact_cost=lambda theta: model.exact_costs(theta)[cost],
            settings=settings,
            rng=context.rng,
            on_iteration=on_iteration,
        )
    seconds = time.perf_counter() - started
    logger.info(
        "TRAINING_COMPLETED | stop_reason=%s | iterations=%d | seconds=%.1f",
        result["stop_reason"],
        result["iterations"],
        seconds,
    )
    logger.info("EVALUATION_STARTED | split=final")
    final_costs = model.exact_costs(result["parameters"])
    faithful = (
        final_costs["local"] - 1e-12
        <= final_costs["global"]
        <= n_photons * final_costs["local"] + 1e-12
    )
    logger.info(
        "EVALUATION_COMPLETED | split=final | exact_C_G=%.6e | exact_C_L=%.6e | faithfulness_holds=%s",
        final_costs["global"],
        final_costs["local"],
        faithful,
    )
    _write_rows(context.run_dir / "iterations.csv", records)
    np.save(context.run_dir / "final_parameters.npy", result["parameters"])
    logger.info("ARTIFACT_WRITTEN | path=final_parameters.npy")
    if math.isnan(final_costs[cost]):
        raise FloatingPointError("Final exact cost is NaN")
    metrics = {
        "experiment": "photonic_training",
        "adaptation": "merlin",
        "hardware": hardware,
        "cost": cost,
        "n_photons": n_photons,
        "n_modes": model.n_modes,
        "depth": depth,
        "n_parameters": model.n_parameters,
        "seed": cfg["seed"],
        "optimizer": cfg["optimizer"],
        "iterations": result["iterations"],
        "stop_reason": result["stop_reason"],
        "cumulative_shots": result["cumulative_shots"],
        "cumulative_evaluations": result["cumulative_evaluations"],
        "final_shots_per_evaluation": result["shots_per_evaluation"],
        "training_seconds": seconds,
        "initial_exact_costs": initial_costs,
        "final_exact_costs": final_costs,
        "final_faithfulness_holds": bool(faithful),
        "trajectory_faithfulness_violations": sum(
            1
            for r in records
            if not (
                r["exact_local_cost"] - 1e-12
                <= r["exact_global_cost"]
                <= n_photons * r["exact_local_cost"] + 1e-12
            )
        ),
        "threshold_crossings": {
            f"{key}<={threshold:g}": _first_crossing(records, key, threshold)
            for key in ("exact_training_cost", "exact_global_cost")
            for threshold in thresholds
        },
    }
    return ExperimentResult(
        metrics=metrics,
        dataset=PHOTONIC_TRAINING_DATASET,
        artifacts={
            "iterations": "iterations.csv",
            "final_parameters": "final_parameters.npy",
        },
    )
