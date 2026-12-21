"""Experiments of the reproduction: gradient check, circuit counts, imputation.

Each function returns ``(dataset_description, metrics)`` and may write extra
artifacts into the run directory; the runner owns the run lifecycle.
"""

from __future__ import annotations

import logging
import math
from pathlib import Path

import numpy as np
import torch

from runtime_lib.dtypes import dtype_torch

from .circuit import (
    butterfly_layers,
    local_z_expectations,
    parity_expectation_from_state,
    statevector_final_state,
    statevector_z_expectations,
)
from .data import load_table, make_folds
from .experiment_logging import write_json
from .gradients import (
    circuit_counts,
    parallel_shift_derivative,
    per_parameter_shift_jacobian,
)
from .imputation import evaluate_fold

logger = logging.getLogger(__name__)


def _autograd_jacobian(
    evaluate, layer_angles: list[torch.Tensor], layer_index: int
) -> torch.Tensor:
    """Jacobian of ``evaluate`` w.r.t. one layer, shape (batch, outputs, gates)."""

    def of_layer(angles: torch.Tensor) -> torch.Tensor:
        replaced = list(layer_angles)
        replaced[layer_index] = angles
        return evaluate(replaced)

    return torch.autograd.functional.jacobian(of_layer, layer_angles[layer_index])


def run_gradient_check(cfg: dict, run_dir: Path) -> tuple[dict, dict]:
    """E1: test Eq. 6 and Eq. 7 against automatic differentiation.

    For every qubit count and every Butterfly layer the check reports:

    - ``per_parameter_shift_error``: Eq. 6 vs autograd for ``d<Z_k>/d theta_i``;
    - ``parallel_shift_vs_sum_error``: Eq. 7 vs the sum over the layer's
      angles of the exact derivatives (what a simultaneous shift can at best
      measure);
    - ``gates_per_output``: how many gates of the layer each ``<Z_k>`` depends
      on. Eq. 7 separates the individual gradients only when this is 1;
    - ``parallel_shift_gradient_error``: error of the per-angle gradient of a
      random linear loss recovered from Eq. 7 by assigning each output to the
      gate acting on its qubit;
    - ``parity_gradient_max``: largest autograd gradient of ``<Z^(x n)>``;
    - ``local_vs_statevector_error``: fast simulator vs full statevector.

    Parameters
    ----------
    cfg : dict
        Resolved configuration; block ``gradient_check`` with ``n_qubits``
        (list), ``batch_size`` and ``angle_scale``.
    run_dir : pathlib.Path
        Run directory (no extra artifact is written).

    Returns
    -------
    tuple[dict, dict]
        Dataset description and metrics.
    """
    options = cfg["gradient_check"]
    dtype = dtype_torch(cfg["dtype"])
    device = torch.device(cfg["device"])
    generator = torch.Generator().manual_seed(cfg["seed"])
    logger.info(
        "DATASET_READY | name=random_inputs | batch_size=%d", options["batch_size"]
    )
    rows = []
    for n_qubits in options["n_qubits"]:
        n_layers = int(math.log2(n_qubits))
        inputs = (
            torch.rand(options["batch_size"], n_qubits, generator=generator) * 2 - 1
        ).to(device, dtype)
        angles = [
            (
                (torch.rand(n_qubits // 2, generator=generator) * 2 - 1)
                * options["angle_scale"]
            ).to(device, dtype)
            for _ in range(n_layers)
        ]

        def z_values(layer_angles: list[torch.Tensor], inputs=inputs) -> torch.Tensor:
            return statevector_z_expectations(inputs, layer_angles)

        def parity_values(
            layer_angles: list[torch.Tensor], inputs=inputs
        ) -> torch.Tensor:
            state = statevector_final_state(inputs, layer_angles)
            return parity_expectation_from_state(state).unsqueeze(-1)

        with torch.no_grad():
            simulator_error = float(
                (z_values(angles) - local_z_expectations(inputs, angles)).abs().max()
            )
        loss_weights = torch.randn(n_qubits, generator=generator).to(device, dtype)
        pairs_per_layer = butterfly_layers(n_qubits)
        for layer_index in range(n_layers):
            exact = _autograd_jacobian(z_values, angles, layer_index)
            with torch.no_grad():
                shifted = per_parameter_shift_jacobian(z_values, angles, layer_index)
                parallel = parallel_shift_derivative(z_values, angles, layer_index)
            parity_gradient = _autograd_jacobian(parity_values, angles, layer_index)
            dependence = (
                (exact.abs() > options["dependence_threshold"]).any(dim=0).sum(dim=-1)
            )

            # Gradient of loss = sum_k w_k <Z_k>, averaged over the batch.
            exact_gradient = (
                torch.einsum("k,bki->i", loss_weights, exact) / inputs.shape[0]
            )
            recovered = torch.zeros_like(exact_gradient)
            for gate_index, pair in enumerate(pairs_per_layer[layer_index]):
                for qubit in pair:
                    recovered[gate_index] += (
                        loss_weights[qubit] * parallel[:, qubit].mean()
                    )
            row = {
                "n_qubits": n_qubits,
                "layer": layer_index,
                "is_last_layer": layer_index == n_layers - 1,
                "per_parameter_shift_error": float((shifted - exact).abs().max()),
                "parallel_shift_vs_sum_error": float(
                    (parallel - exact.sum(dim=-1)).abs().max()
                ),
                "gates_per_output_max": int(dependence.max()),
                "parallel_shift_gradient_error": float(
                    (recovered - exact_gradient).abs().max()
                ),
                "exact_gradient_norm": float(exact_gradient.norm()),
                "parity_gradient_max": float(parity_gradient.abs().max()),
                "local_vs_statevector_error": simulator_error,
            }
            rows.append(row)
            logger.info("EVALUATION_COMPLETED | check=gradient | %s", row)
    last_rows = [row for row in rows if row["is_last_layer"]]
    metrics = {
        "experiment": "gradient_check",
        "rows": rows,
        "summary": {
            "max_per_parameter_shift_error": max(
                r["per_parameter_shift_error"] for r in rows
            ),
            "max_last_layer_parallel_gradient_error": max(
                r["parallel_shift_gradient_error"] for r in last_rows
            ),
            "max_earlier_layer_parallel_gradient_error": max(
                (
                    r["parallel_shift_gradient_error"]
                    for r in rows
                    if not r["is_last_layer"]
                ),
                default=None,
            ),
            "max_parity_gradient": max(r["parity_gradient_max"] for r in rows),
            "max_local_vs_statevector_error": max(
                r["local_vs_statevector_error"] for r in rows
            ),
        },
    }
    dataset = {
        "name": "random_inputs",
        "splits": None,
        "preprocessing": "uniform inputs in [-1, 1], uniform angles",
        "subset": f"batch_size={options['batch_size']}",
    }
    return dataset, metrics


def run_circuit_counts(cfg: dict, run_dir: Path) -> tuple[dict, dict]:
    """E2: count shifted circuits per optimisation step (paper Table I).

    Besides the closed-form counts, the number of circuit evaluations of one
    parallel-shift training step of the coupling layer is measured on the
    implemented layer.

    Parameters
    ----------
    cfg : dict
        Resolved configuration; block ``circuit_counts`` with ``n_qubits``
        (list), ``paper_table`` and ``measure_batch_size``.
    run_dir : pathlib.Path
        Run directory (no extra artifact is written).

    Returns
    -------
    tuple[dict, dict]
        Dataset description and metrics.
    """
    from .models import ButterflyQNNLayer

    options = cfg["circuit_counts"]
    dtype = dtype_torch(cfg["dtype"])
    logger.info("DATASET_READY | name=none")
    rows = []
    for n_qubits in options["n_qubits"]:
        counts = circuit_counts(n_qubits)
        layer = ButterflyQNNLayer(
            n_qubits, int(math.log2(n_qubits)), angle_init_scale=math.pi
        )
        layer.to(dtype)
        layer.gradient_method = "parallel_shift_last_layer"
        layer.train()
        inputs = torch.rand(options["measure_batch_size"], n_qubits, dtype=dtype)
        layer(inputs).sum().backward()
        paper = options["paper_table"].get(str(n_qubits))
        row = {
            "n_qubits": n_qubits,
            **counts,
            # One unshifted circuit for the loss value plus the four shifts.
            "measured_evaluations_last_layer_step": layer.circuit_evaluations,
            "paper_per_parameter_shift": None if paper is None else paper["ps"],
            "paper_parallel_shift": None if paper is None else paper["pps"],
        }
        rows.append(row)
        logger.info("EVALUATION_COMPLETED | check=circuit_counts | %s", row)
    compared = [row for row in rows if row["paper_per_parameter_shift"] is not None]
    metrics = {
        "experiment": "circuit_counts",
        "rows": rows,
        "summary": {
            "table_rows_compared": len(compared),
            "all_per_parameter_counts_match": all(
                row["per_parameter_shift"] == row["paper_per_parameter_shift"]
                for row in compared
            ),
            "all_parallel_counts_match": all(
                row["parallel_shift_all_layers"] == row["paper_parallel_shift"]
                for row in compared
            ),
        },
    }
    dataset = {"name": "none", "splits": None, "preprocessing": None, "subset": None}
    return dataset, metrics


def run_imputation(cfg: dict, run_dir: Path) -> tuple[dict, dict]:
    """E3-E7: impute every fold with every configured method and score AUC.

    Writes ``training_curves.json`` (per fold and network method: selected
    learning rate and per-epoch errors) next to the metrics.

    Parameters
    ----------
    cfg : dict
        Resolved configuration with ``dataset``, ``methods``, ``one_feature``
        and ``downstream``.
    run_dir : pathlib.Path
        Run directory.

    Returns
    -------
    tuple[dict, dict]
        Dataset description and metrics. ``summary`` holds, per method, the
        mean and the standard deviation of the AUC over the folds of this
        seed; statistics over seeds are computed by ``utils/aggregate.py``.
    """
    seed = cfg["seed"]
    table = load_table(cfg)
    folds = make_folds(table, cfg["dataset"], seed)
    logger.info(
        "DATASET_READY | name=%s | rows=%d | features=%d | positive_rate=%.4f | folds=%d | missing_rate=%.2f",
        table.name,
        table.features.shape[0],
        table.features.shape[1],
        float(table.outcome.mean()),
        len(folds),
        cfg["dataset"]["missing_rate"],
    )
    logger.info(
        "TRAINING_STARTED | methods=%d | folds=%d", len(cfg["methods"]), len(folds)
    )
    fold_metrics, curves = [], {}
    for fold in folds:
        metrics_of_fold, curves_of_fold = evaluate_fold(fold, cfg, seed)
        fold_metrics.append(metrics_of_fold)
        curves[str(fold.index)] = curves_of_fold
        logger.info("TRAIN_FOLD_COMPLETED | fold=%d/%d", fold.index + 1, len(folds))
    write_json(run_dir / "training_curves.json", curves)
    logger.info("ARTIFACT_WRITTEN | path=training_curves.json")

    summary = {}
    for method in cfg["methods"]:
        name = method["name"]
        aucs = [entry["methods"][name]["auc"] for entry in fold_metrics]
        rmses = [entry["methods"][name].get("target_rmse") for entry in fold_metrics]
        summary[name] = {
            "auc_mean": float(np.mean(aucs)),
            "auc_std_over_folds": float(np.std(aucs)),
            "target_rmse_mean": (
                None if any(value is None for value in rmses) else float(np.mean(rmses))
            ),
        }
    metrics = {
        "experiment": "imputation",
        "seed": seed,
        "folds": fold_metrics,
        "summary": summary,
    }
    dataset = {
        "name": table.name,
        "splits": f"stratified {cfg['dataset']['n_folds']}-fold, seed {seed}",
        "preprocessing": f"MCAR mask, rate {cfg['dataset']['missing_rate']}, per split",
        "subset": f"{table.features.shape[0]} rows x {table.features.shape[1]} features",
    }
    return dataset, metrics


EXPERIMENTS = {
    "gradient_check": run_gradient_check,
    "circuit_counts": run_circuit_counts,
    "imputation": run_imputation,
}
