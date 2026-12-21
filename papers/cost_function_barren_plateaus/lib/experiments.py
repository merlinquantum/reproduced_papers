"""Experiment implementations E1-E7 (experiment table in README.md).

Every function has the signature ``run_<name>(cfg, context) -> ExperimentResult``
and reads only its own config section, failing on missing keys. Gradient
variances use exact simulators (no shot noise); only the autoencoder training
(E3/E4) uses finite shots, as in the paper.
"""

from __future__ import annotations

import csv
import logging
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from . import bounds, warmup
from .ansatz import select_target_block
from .autoencoder import AutoencoderModel, parameter_shift_cost_gradients
from .data import ENSEMBLE_NAME, autoencoder_ensemble, build_dataloader
from .gradient_sampling import haar_ala_gradient_pair
from .optimizer import (
    IterationRecord,
    OptimizerSettings,
    run_variable_shot_subspace_search,
)
from .simulators import resolve_backend
from .statistics import (
    fit_log_linear,
    fit_log_log,
    summarize_gradients,
    wilson_interval,
)

logger = logging.getLogger(__name__)

RANDOM_CIRCUITS_DATASET = {
    "name": "random_circuit_parameters (generated; no external data)",
    "splits": ["none"],
    "preprocessing": "none",
    "subset": "full",
}


@dataclass
class RunContext:
    """Per-run resources handed to an experiment by the runner.

    Attributes
    ----------
    run_dir : pathlib.Path
        Output directory of the run.
    rng : numpy.random.Generator
        Seeded generator; the only randomness source of the experiment.
    report_progress : callable
        ``report_progress(current, total, unit)`` updates ``run_status.json``.
    """

    run_dir: Path
    rng: np.random.Generator
    report_progress: Callable[[float, float, str], None]


@dataclass
class ExperimentResult:
    """Structured result returned to the runner.

    Attributes
    ----------
    metrics : dict
        JSON-serialisable metrics written to ``metrics.json``.
    dataset : dict
        ``name``, ``splits``, ``preprocessing``, ``subset`` for ``run_status.json``.
    artifacts : dict[str, str]
        Extra artifact files written, as paths relative to the run directory.
    """

    metrics: dict
    dataset: dict
    artifacts: dict[str, str] = field(default_factory=dict)


def _write_rows(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"No rows to write to {path}")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    logger.info("ARTIFACT_WRITTEN | path=%s | rows=%d", path.name, len(rows))


def _int_list(values, name: str) -> list[int]:
    if not isinstance(values, list) or not values:
        raise ValueError(f"{name} must be a non-empty list of integers")
    return [int(value) for value in values]


# --------------------------------------------------------------------------
# E1: warm-up gradient variances and Fig. 2 landscapes
# --------------------------------------------------------------------------


def run_warmup_variance(cfg: dict, context: RunContext) -> ExperimentResult:
    """E1: Monte-Carlo gradient variances of the warm-up costs vs closed forms (claim C5)."""
    section = cfg["warmup"]
    qubit_counts = _int_list(section["n_qubits"], "warmup.n_qubits")
    samples = int(section["samples"])
    n_bootstrap = int(section["bootstrap"])
    landscape = section["landscape"]
    logger.info(
        "DATASET_READY | dataset=%s | n_qubits=%s | samples=%d",
        RANDOM_CIRCUITS_DATASET["name"],
        qubit_counts,
        samples,
    )
    rows = []
    for index, n_qubits in enumerate(qubit_counts, start=1):
        logger.info(
            "EVALUATION_STARTED | experiment=warmup_variance | n_qubits=%d", n_qubits
        )
        thetas = warmup.sample_uniform_angles(samples, n_qubits, context.rng)
        global_gradients = -warmup.parameter_shift_gradient(
            warmup.global_fidelity, thetas, 0
        )
        local_gradients = warmup.parameter_shift_gradient(warmup.local_cost, thetas, 0)
        stats_global = summarize_gradients(global_gradients, context.rng, n_bootstrap)
        stats_local = summarize_gradients(local_gradients, context.rng, n_bootstrap)
        expected_global = bounds.warmup_global_gradient_variance(n_qubits)
        expected_local = bounds.warmup_local_gradient_variance(n_qubits)
        row = {
            "n_qubits": n_qubits,
            "samples": samples,
            **{f"global_{key}": value for key, value in stats_global.items()},
            "global_closed_form": expected_global,
            "global_closed_form_in_ci": stats_global["variance_ci_low"]
            <= expected_global
            <= stats_global["variance_ci_high"],
            **{f"local_{key}": value for key, value in stats_local.items()},
            "local_closed_form": expected_local,
            "local_closed_form_in_ci": stats_local["variance_ci_low"]
            <= expected_local
            <= stats_local["variance_ci_high"],
        }
        rows.append(row)
        logger.info(
            "EVALUATION_COMPLETED | experiment=warmup_variance | n_qubits=%d | var_global=%.4e "
            "(closed form %.4e) | var_local=%.4e (closed form %.4e)",
            n_qubits,
            stats_global["variance"],
            expected_global,
            stats_local["variance"],
            expected_local,
        )
        context.report_progress(index, len(qubit_counts), "qubit_counts")
    _write_rows(context.run_dir / "warmup_variance.csv", rows)

    grid = np.linspace(-np.pi, np.pi, int(landscape["grid_points"]))
    theta_1, theta_2 = np.meshgrid(grid, grid, indexing="ij")
    scatter = context.rng.uniform(
        -np.pi, np.pi, size=(int(landscape["random_points"]), 2)
    )
    landscape_arrays = {"grid": grid, "scatter": scatter}
    for n_qubits in _int_list(landscape["n_qubits"], "warmup.landscape.n_qubits"):
        surface_global, surface_local = warmup.landscape_slice(
            n_qubits, theta_1, theta_2
        )
        points_global, points_local = warmup.landscape_slice(
            n_qubits, scatter[:, 0], scatter[:, 1]
        )
        landscape_arrays.update(
            {
                f"global_surface_n{n_qubits}": surface_global,
                f"local_surface_n{n_qubits}": surface_local,
                f"global_points_n{n_qubits}": points_global,
                f"local_points_n{n_qubits}": points_local,
            }
        )
    np.savez(context.run_dir / "fig2_landscape.npz", **landscape_arrays)
    logger.info("ARTIFACT_WRITTEN | path=fig2_landscape.npz")
    return ExperimentResult(
        metrics={
            "experiment": "warmup_variance",
            "rows": rows,
            "all_global_closed_forms_in_ci": all(
                r["global_closed_form_in_ci"] for r in rows
            ),
            "all_local_closed_forms_in_ci": all(
                r["local_closed_form_in_ci"] for r in rows
            ),
        },
        dataset=RANDOM_CIRCUITS_DATASET,
        artifacts={"table": "warmup_variance.csv", "landscape": "fig2_landscape.npz"},
    )


# --------------------------------------------------------------------------
# E2: narrow gorge (Proposition 1)
# --------------------------------------------------------------------------


def run_narrow_gorge(cfg: dict, context: RunContext) -> ExperimentResult:
    """E2: Monte-Carlo ``Pr{C <= delta}`` vs the Proposition 1 bounds (claim C6)."""
    section = cfg["narrow_gorge"]
    qubit_counts = _int_list(section["n_qubits"], "narrow_gorge.n_qubits")
    global_deltas = [float(d) for d in section["global_deltas"]]
    local_deltas = [float(d) for d in section["local_deltas"]]
    samples = int(section["samples"])
    chunk = int(section["chunk_size"])
    logger.info(
        "DATASET_READY | dataset=%s | samples=%d",
        RANDOM_CIRCUITS_DATASET["name"],
        samples,
    )
    rows = []
    for index, n_qubits in enumerate(qubit_counts, start=1):
        logger.info(
            "EVALUATION_STARTED | experiment=narrow_gorge | n_qubits=%d", n_qubits
        )
        global_hits = np.zeros(len(global_deltas), dtype=np.int64)
        local_hits = np.zeros(len(local_deltas), dtype=np.int64)
        remaining = samples
        while remaining:
            batch = min(chunk, remaining)
            thetas = warmup.sample_uniform_angles(batch, n_qubits, context.rng)
            global_values, local_values = (
                warmup.global_cost(thetas),
                warmup.local_cost(thetas),
            )
            global_hits += np.array(
                [np.count_nonzero(global_values <= d) for d in global_deltas]
            )
            local_hits += np.array(
                [np.count_nonzero(local_values <= d) for d in local_deltas]
            )
            remaining -= batch
        for cost, deltas, hits, bound_fn, kind in (
            (
                "global",
                global_deltas,
                global_hits,
                bounds.narrow_gorge_global_upper_bound,
                "upper",
            ),
            (
                "local",
                local_deltas,
                local_hits,
                bounds.narrow_gorge_local_lower_bound,
                "lower",
            ),
        ):
            for delta, count in zip(deltas, hits):
                low, high = wilson_interval(int(count), samples)
                bound = bound_fn(n_qubits, delta)
                consistent = low <= bound if kind == "upper" else high >= bound
                rows.append(
                    {
                        "n_qubits": n_qubits,
                        "cost": cost,
                        "delta": delta,
                        "samples": samples,
                        "probability": count / samples,
                        "ci_low": low,
                        "ci_high": high,
                        "bound": bound,
                        "bound_kind": kind,
                        "consistent_with_bound": consistent,
                    }
                )
        logger.info(
            "EVALUATION_COMPLETED | experiment=narrow_gorge | n_qubits=%d | Pr(C_G<=%.2f)=%.3e | Pr(C_L<=%.2f)=%.3f",
            n_qubits,
            global_deltas[0],
            global_hits[0] / samples,
            local_deltas[0],
            local_hits[0] / samples,
        )
        context.report_progress(index, len(qubit_counts), "qubit_counts")
    _write_rows(context.run_dir / "narrow_gorge.csv", rows)
    return ExperimentResult(
        metrics={
            "experiment": "narrow_gorge",
            "rows": rows,
            "all_consistent_with_bounds": all(r["consistent_with_bound"] for r in rows),
        },
        dataset=RANDOM_CIRCUITS_DATASET,
        artifacts={"table": "narrow_gorge.csv"},
    )


# --------------------------------------------------------------------------
# E6: Haar-block ALA gradient variance vs Theorems 1-2
# --------------------------------------------------------------------------


def _resolve_layer_grid(section: dict, n_qubits: int) -> list[int]:
    layers = section["layers"]
    layers_per_qubit = section["layers_per_qubit"]
    if (layers is None) == (layers_per_qubit is None):
        raise ValueError(
            "Set exactly one of haar_variance.layers and haar_variance.layers_per_qubit"
        )
    if layers is not None:
        return _int_list(layers, "haar_variance.layers")
    return [max(1, int(round(float(layers_per_qubit) * n_qubits)))]


def run_haar_variance(cfg: dict, context: RunContext) -> ExperimentResult:
    """E6: sampled gradient mean/variance on the Haar-block ALA vs ``F_n`` and ``G_n`` (C1-C4)."""
    section = cfg["haar_variance"]
    qubit_counts = _int_list(section["n_qubits"], "haar_variance.n_qubits")
    samples = int(section["samples"])
    n_bootstrap = int(section["bootstrap"])
    layer_rule = section["target_layer"]
    position_rule = str(section["target_position"])
    backend_rule = str(section["backend"])
    statevector_max_qubits = int(section["statevector_max_qubits"])
    grid = [(n, L) for n in qubit_counts for L in _resolve_layer_grid(section, n)]
    logger.info(
        "DATASET_READY | dataset=%s | grid=%s | samples=%d",
        RANDOM_CIRCUITS_DATASET["name"],
        grid,
        samples,
    )
    rows = []
    for index, (n_qubits, n_layers) in enumerate(grid, start=1):
        target = select_target_block(n_qubits, n_layers, layer_rule, position_rule)
        backend = resolve_backend(backend_rule, n_qubits, statevector_max_qubits)
        logger.info(
            "EVALUATION_STARTED | experiment=haar_variance | n=%d | L=%d | target_layer=%d | "
            "target_qubits=(%d,%d) | backend=%s",
            n_qubits,
            n_layers,
            target.layer,
            target.first_qubit,
            target.first_qubit + 1,
            backend,
        )
        gradients = np.array(
            [
                haar_ala_gradient_pair(n_qubits, n_layers, target, backend, context.rng)
                for _ in range(samples)
            ]
        )
        stats_global = summarize_gradients(gradients[:, 0], context.rng, n_bootstrap)
        stats_local = summarize_gradients(gradients[:, 1], context.rng, n_bootstrap)
        upper = bounds.theorem1_global_upper_bound(n_qubits, n_layers, target.layer)
        lower = bounds.theorem2_local_lower_bound(n_qubits, n_layers, target)
        single_layer = (
            bounds.single_layer_local_variance(n_qubits) if n_layers == 1 else None
        )
        row = {
            "n_qubits": n_qubits,
            "layers": n_layers,
            "target_layer": target.layer,
            "target_first_qubit": target.first_qubit,
            "backend": backend,
            "samples": samples,
            **{f"global_{key}": value for key, value in stats_global.items()},
            "theorem1_upper_bound": upper,
            "global_consistent_with_theorem1": stats_global["variance_ci_low"] <= upper,
            **{f"local_{key}": value for key, value in stats_local.items()},
            "theorem2_lower_bound": lower,
            "local_consistent_with_theorem2": stats_local["variance_ci_high"] >= lower,
            "single_layer_exact_local": single_layer
            if single_layer is not None
            else "",
            "single_layer_exact_in_ci": (
                stats_local["variance_ci_low"]
                <= single_layer
                <= stats_local["variance_ci_high"]
                if single_layer is not None
                else ""
            ),
        }
        rows.append(row)
        logger.info(
            "EVALUATION_COMPLETED | experiment=haar_variance | n=%d | L=%d | var_global=%.4e (F_n=%.4e) "
            "| var_local=%.4e (G_n=%.4e) | mean_global=%.2e | mean_local=%.2e",
            n_qubits,
            n_layers,
            stats_global["variance"],
            upper,
            stats_local["variance"],
            lower,
            stats_global["mean"],
            stats_local["mean"],
        )
        context.report_progress(index, len(grid), "grid_points")
    _write_rows(context.run_dir / "haar_variance.csv", rows)
    fits = {}
    for n_layers in sorted({row["layers"] for row in rows}):
        selected = [row for row in rows if row["layers"] == n_layers]
        if len(selected) < 3:
            continue
        n_values = np.array([row["n_qubits"] for row in selected], float)
        for cost in ("global", "local"):
            variances = np.array([row[f"{cost}_variance"] for row in selected])
            fits[f"L{n_layers}_{cost}"] = {
                "exponential": fit_log_linear(n_values, variances),
                "power_law": fit_log_log(n_values, variances),
            }
    return ExperimentResult(
        metrics={
            "experiment": "haar_variance",
            "rows": rows,
            "fits": fits,
            "all_global_consistent_with_theorem1": all(
                r["global_consistent_with_theorem1"] for r in rows
            ),
            "all_local_consistent_with_theorem2": all(
                r["local_consistent_with_theorem2"] for r in rows
            ),
        },
        dataset=RANDOM_CIRCUITS_DATASET,
        artifacts={"table": "haar_variance.csv"},
    )


# --------------------------------------------------------------------------
# E5 / E7: autoencoder ansatz without training
# --------------------------------------------------------------------------


def _autoencoder_model(cfg: dict, n_b: int, n_layers: int) -> AutoencoderModel:
    section = cfg["autoencoder"]
    n_a = int(section["n_a"])
    backend = resolve_backend(
        str(section["backend"]), n_a + n_b, int(section["statevector_max_qubits"])
    )
    return AutoencoderModel(
        n_a=n_a,
        n_b=n_b,
        n_layers=n_layers,
        ensemble=autoencoder_ensemble(n_a, n_b),
        backend=backend,
    )


def _initial_parameters(
    cfg: dict, n_parameters: int, rng: np.random.Generator
) -> np.ndarray:
    section = cfg["autoencoder"]
    low, high = float(section["init_low"]), float(section["init_high"])
    return rng.uniform(low, high, size=n_parameters)


def _ensemble_dataset(cfg: dict) -> dict:
    return {
        "name": f"{ENSEMBLE_NAME} (Eqs. 21-22; generated)",
        "splits": ["train"],
        "preprocessing": "none",
        "subset": f"n_A={cfg['autoencoder']['n_a']}",
    }


def _resolve_parameter_index(rule, n_parameters: int) -> int:
    if rule == "first":
        return 0
    if rule == "middle":
        return n_parameters // 2
    if rule == "last":
        return n_parameters - 1
    if isinstance(rule, int) and 0 <= rule < n_parameters:
        return rule
    raise ValueError(f"Invalid parameter rule {rule!r} for {n_parameters} parameters")


def run_autoencoder_variance(cfg: dict, context: RunContext) -> ExperimentResult:
    """E7: exact ``Var[dC_G']`` and ``Var[dC_L']`` on the RY-CZ ansatz vs n_B (claim C11)."""
    section = cfg["autoencoder_variance"]
    trash_sizes = _int_list(section["n_b"], "autoencoder_variance.n_b")
    n_layers = int(section["layers"])
    samples = int(section["samples"])
    n_bootstrap = int(section["bootstrap"])
    parameter_rules = section["parameters"]
    logger.info(
        "DATASET_READY | dataset=%s | n_b=%s | samples=%d",
        ENSEMBLE_NAME,
        trash_sizes,
        samples,
    )
    rows = []
    for index, n_b in enumerate(trash_sizes, start=1):
        model = _autoencoder_model(cfg, n_b, n_layers)
        logger.info(
            "EVALUATION_STARTED | experiment=autoencoder_variance | n_b=%d | L=%d | parameters=%d | backend=%s",
            n_b,
            n_layers,
            model.n_parameters,
            model.backend,
        )
        for rule in parameter_rules:
            parameter_index = _resolve_parameter_index(rule, model.n_parameters)
            pairs = []
            for _ in range(samples):
                theta = _initial_parameters(cfg, model.n_parameters, context.rng)
                gradients = parameter_shift_cost_gradients(
                    model, theta, parameter_index
                )
                pairs.append((gradients["global"], gradients["local"]))
            pairs = np.array(pairs)
            stats_global = summarize_gradients(pairs[:, 0], context.rng, n_bootstrap)
            stats_local = summarize_gradients(pairs[:, 1], context.rng, n_bootstrap)
            rows.append(
                {
                    "n_b": n_b,
                    "layers": n_layers,
                    "parameter_rule": rule,
                    "parameter_index": parameter_index,
                    "samples": samples,
                    "backend": model.backend,
                    **{f"global_{key}": value for key, value in stats_global.items()},
                    **{f"local_{key}": value for key, value in stats_local.items()},
                }
            )
            logger.info(
                "EVALUATION_COMPLETED | experiment=autoencoder_variance | n_b=%d | parameter=%s(%d) | "
                "var_global=%.4e | var_local=%.4e",
                n_b,
                rule,
                parameter_index,
                stats_global["variance"],
                stats_local["variance"],
            )
        context.report_progress(index, len(trash_sizes), "trash_sizes")
    _write_rows(context.run_dir / "autoencoder_variance.csv", rows)
    fits = {}
    for rule in parameter_rules:
        selected = [row for row in rows if row["parameter_rule"] == rule]
        if len(selected) < 3:
            continue
        n_values = np.array([row["n_b"] for row in selected], float)
        for cost in ("global", "local"):
            variances = np.array([row[f"{cost}_variance"] for row in selected])
            if np.all(variances > 0):
                fits[f"{rule}_{cost}"] = {
                    "exponential": fit_log_linear(n_values, variances),
                    "power_law": fit_log_log(n_values, variances),
                }
    return ExperimentResult(
        metrics={"experiment": "autoencoder_variance", "rows": rows, "fits": fits},
        dataset=_ensemble_dataset(cfg),
        artifacts={"table": "autoencoder_variance.csv"},
    )


def run_faithfulness(cfg: dict, context: RunContext) -> ExperimentResult:
    """E5: check ``C_L' <= C_G' <= n_B C_L'`` (Supp. Note 9) at random parameters (claim C9)."""
    section = cfg["faithfulness"]
    trash_sizes = _int_list(section["n_b"], "faithfulness.n_b")
    n_layers = int(section["layers"])
    samples = int(section["samples"])
    tolerance = float(section["tolerance"])
    logger.info(
        "DATASET_READY | dataset=%s | n_b=%s | samples=%d",
        ENSEMBLE_NAME,
        trash_sizes,
        samples,
    )
    rows = []
    for index, n_b in enumerate(trash_sizes, start=1):
        model = _autoencoder_model(cfg, n_b, n_layers)
        logger.info("EVALUATION_STARTED | experiment=faithfulness | n_b=%d", n_b)
        lower_margins, upper_margins = [], []
        global_values, local_values = [], []
        for _ in range(samples):
            costs = model.exact_costs(
                _initial_parameters(cfg, model.n_parameters, context.rng)
            )
            lower_margins.append(costs["global"] - costs["local"])
            upper_margins.append(n_b * costs["local"] - costs["global"])
            global_values.append(costs["global"])
            local_values.append(costs["local"])
        lower_margins, upper_margins = np.array(lower_margins), np.array(upper_margins)
        violations = int(
            np.count_nonzero(
                (lower_margins < -tolerance) | (upper_margins < -tolerance)
            )
        )
        rows.append(
            {
                "n_b": n_b,
                "layers": n_layers,
                "samples": samples,
                "violations": violations,
                "min_lower_margin": float(lower_margins.min()),
                "min_upper_margin": float(upper_margins.min()),
                "mean_global_cost": float(np.mean(global_values)),
                "mean_local_cost": float(np.mean(local_values)),
                "min_global_cost": float(np.min(global_values)),
                "min_local_cost": float(np.min(local_values)),
            }
        )
        logger.info(
            "EVALUATION_COMPLETED | experiment=faithfulness | n_b=%d | violations=%d | mean C_G'=%.4f | mean C_L'=%.4f",
            n_b,
            violations,
            np.mean(global_values),
            np.mean(local_values),
        )
        context.report_progress(index, len(trash_sizes), "trash_sizes")
    _write_rows(context.run_dir / "faithfulness.csv", rows)
    return ExperimentResult(
        metrics={
            "experiment": "faithfulness",
            "rows": rows,
            "total_violations": int(sum(row["violations"] for row in rows)),
        },
        dataset=_ensemble_dataset(cfg),
        artifacts={"table": "faithfulness.csv"},
    )


# --------------------------------------------------------------------------
# E3 / E4: autoencoder training with the variable-shot subspace optimizer
# --------------------------------------------------------------------------


def _first_crossing(records: list[dict], key: str, threshold: float) -> dict | None:
    for record in records:
        if record[key] <= threshold:
            return {
                "iteration": record["iteration"],
                "cumulative_shots": record["cumulative_shots"],
            }
    return None


def run_autoencoder_training(cfg: dict, context: RunContext) -> ExperimentResult:
    """E3/E4: train ``C_G'`` or ``C_L'`` with the paper's variable-shot optimizer (C7, C8, C10)."""
    section = cfg["autoencoder"]
    cost = str(section["cost"])
    if cost not in ("global", "local"):
        raise ValueError(f"autoencoder.cost must be 'global' or 'local', got {cost!r}")
    n_b, n_layers = int(section["n_b"]), int(section["layers"])
    settings = OptimizerSettings.from_config(cfg["optimizer"])
    thresholds = [float(t) for t in cfg["training_report"]["cost_thresholds"]]

    ensemble = build_dataloader(cfg, split="train")
    model = _autoencoder_model(cfg, n_b, n_layers)
    if [m.bits for m in model.ensemble] != [m.bits for m in ensemble]:
        raise RuntimeError("Model ensemble does not match the data loader ensemble")
    logger.info(
        "DATASET_READY | dataset=%s | members=%d | n_a=%d | n_b=%d | bits=%s | probabilities=%s",
        ENSEMBLE_NAME,
        len(ensemble),
        model.n_a,
        n_b,
        ["".join(map(str, m.bits)) for m in ensemble],
        [round(m.probability, 6) for m in ensemble],
    )
    initial = _initial_parameters(cfg, model.n_parameters, context.rng)
    initial_costs = model.exact_costs(initial)
    logger.info(
        "EVALUATION_COMPLETED | split=initial | exact_C_G=%.6e | exact_C_L=%.6e",
        initial_costs["global"],
        initial_costs["local"],
    )
    records: list[dict] = []
    logger.info(
        "TRAINING_STARTED | cost=%s | n_b=%d | L=%d | parameters=%d | backend=%s | optimizer=%s",
        cost,
        n_b,
        n_layers,
        model.n_parameters,
        model.backend,
        settings,
    )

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
    logger.info(
        "TRAINING_COMPLETED | stop_reason=%s | iterations=%d",
        result["stop_reason"],
        result["iterations"],
    )

    logger.info("EVALUATION_STARTED | split=final")
    final_costs = model.exact_costs(result["parameters"])
    faithful = (
        final_costs["local"] - 1e-12
        <= final_costs["global"]
        <= n_b * final_costs["local"] + 1e-12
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
    trajectory_violations = sum(
        1
        for r in records
        if not (
            r["exact_local_cost"] - 1e-12
            <= r["exact_global_cost"]
            <= n_b * r["exact_local_cost"] + 1e-12
        )
    )
    metrics = {
        "experiment": "autoencoder_training",
        "cost": cost,
        "n_a": model.n_a,
        "n_b": n_b,
        "layers": n_layers,
        "n_parameters": model.n_parameters,
        "backend": model.backend,
        "seed": cfg["seed"],
        "optimizer": cfg["optimizer"],
        "iterations": result["iterations"],
        "stop_reason": result["stop_reason"],
        "cumulative_shots": result["cumulative_shots"],
        "cumulative_evaluations": result["cumulative_evaluations"],
        "final_shots_per_evaluation": result["shots_per_evaluation"],
        "initial_exact_costs": initial_costs,
        "final_exact_costs": final_costs,
        "final_faithfulness_holds": bool(faithful),
        "trajectory_faithfulness_violations": trajectory_violations,
        "threshold_crossings": {
            f"{key}<={threshold:g}": _first_crossing(records, key, threshold)
            for key in ("exact_training_cost", "exact_global_cost")
            for threshold in thresholds
        },
    }
    if math.isnan(final_costs[cost]):
        raise FloatingPointError("Final exact cost is NaN")
    return ExperimentResult(
        metrics=metrics,
        dataset=_ensemble_dataset(cfg),
        artifacts={
            "iterations": "iterations.csv",
            "final_parameters": "final_parameters.npy",
        },
    )


def _merlin_adaptation(name: str) -> Callable[[dict, RunContext], ExperimentResult]:
    """Defer importing the Phase 4 MerLin adaptation until one of its experiments runs.

    The qubit experiments above do not need MerLin or Perceval installed.
    """

    def run(cfg: dict, context: RunContext) -> ExperimentResult:
        from . import photonic_experiments

        return getattr(photonic_experiments, f"run_{name}")(cfg, context)

    run.__name__ = f"run_{name}"
    return run


EXPERIMENTS: dict[str, Callable[[dict, RunContext], ExperimentResult]] = {
    "warmup_variance": run_warmup_variance,
    "narrow_gorge": run_narrow_gorge,
    "haar_variance": run_haar_variance,
    "autoencoder_variance": run_autoencoder_variance,
    "faithfulness": run_faithfulness,
    "autoencoder_training": run_autoencoder_training,
    # Phase 4 MerLin adaptation (photonic analogue; README "Photonic Assessment and MerLin Extension").
    "photonic_variance": _merlin_adaptation("photonic_variance"),
    "photonic_training": _merlin_adaptation("photonic_training"),
}
