"""Build the final-run sweep plan from a completed tuning sweep.

Reads ``outdir/sweeps/tune_<task>_lr/summary.json``, refuses a partial tuning
sweep, and writes ``configs/sweeps/final_<task>.json`` (5 paired seeds, each
optimizer at its validation-selected learning rate, no validation holdout, so
the optimizers train on the full training pool as in the paper) plus
``results/selected_lr_<task>.json`` recording the selection.

Usage: ``python utils/make_final_plan.py e1|e2|merlin_e1|central_e1|classical_e1``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sweep_summary import _select  # noqa: E402

PROJECT_DIR = Path(__file__).resolve().parents[1]
TASKS = {
    "e1": ("mnist_binary_2_5", [2, 5], 4),
    "e2": ("mnist_ternary_1_3_7", [1, 3, 7], 3),
    "merlin_e1": ("mnist_binary_2_5", [2, 5], 4),
    "central_e1": ("mnist_binary_2_5", [2, 5], 4),
    "classical_e1": ("mnist_binary_2_5", [2, 5], 4),
}
# Fixed values that differ from the gate-model plans. The MerLin adaptation runs
# in float64 (the QGT solve is conditioned by damping 1e-3) on the photonic
# model; every value mirrors configs/sweeps/merlin_tune_e1_lr.json.
TASK_FIXED_OVERRIDES = {
    "merlin_e1": {
        "dtype": "float64",
        "model.backend": "merlin",
        "model.n_modes": 8,
        "model.n_photons": 4,
        "model.encoding_scale": 3.141592653589793,
        "natural_gradient.metric_scale": 1.0,
        "natural_gradient.damping": 0.001,
        "natural_gradient.metric_batch_size": 128,
    },
    # Phase 5 centralized control: one client holding the whole training pool.
    "central_e1": {"federated.num_clients": 1},
    # Phase 5 parameter-matched classical control (MLP 8-9-2, 101 parameters).
    "classical_e1": {
        "dtype": "float64",
        "model.backend": "classical",
        "model.hidden_units": 9,
        "model.readout_scale": 1.0,
        "model.init": "glorot",
        "model.init_scale": 1.0,
    },
}
# Optimizers a control did not tune because the problem is mathematically the
# same as an already tuned one: with full local batches and IID equal clients the
# federated aggregate of raw gradients equals the centralized gradient, so SGD,
# Adagrad and Adam inherit the learning rates selected for the federated runs.
INHERITED_LRS = {"central_e1": ("e1", ["sgd", "adagrad", "adam"])}
# Tuning sweeps whose candidates are pooled under one selection rule. E1 has an
# amendment sweep (lr 10.0 added for every optimizer after adagrad's best lr
# sat at the grid edge; see LOG.md Sweep Records).
TUNING_SWEEPS = {
    "e1": ["tune_e1_lr", "tune_e1_lr_ext"],
    "e2": ["tune_e2_lr"],
    "merlin_e1": ["merlin_tune_e1_lr"],
    "central_e1": ["central_tune_e1_lr"],
    "classical_e1": ["classical_tune_e1_lr"],
}
FINAL_SEEDS = [0, 1, 2, 3, 4]
REPORT_METRICS = [
    "final.test.accuracy",
    "final.test.cost",
    "final.train.accuracy",
    "final.train.cost",
]


def build_plan(task: str) -> dict:
    """Return the final-run plan for ``task`` from its tuning summary.

    Parameters
    ----------
    task : str
        ``"e1"``, ``"e2"``, ``"merlin_e1"``, ``"central_e1"`` or ``"classical_e1"``.

    Returns
    -------
    dict
        Sweep plan with one explicit candidate per optimizer.

    Raises
    ------
    RuntimeError
        If the tuning sweep is missing, partial, or has no selection.
    """
    name, classes, workers = TASKS[task]
    rows, rule, sources = [], None, []
    for sweep_id in TUNING_SWEEPS[task]:
        summary_path = PROJECT_DIR / "outdir" / "sweeps" / sweep_id / "summary.json"
        summary = json.loads(summary_path.read_text())
        if summary["verdict"] != "COMPLETE SWEEP":
            raise RuntimeError(f"{summary_path} is not a COMPLETE SWEEP")
        rows += summary["candidates"]
        rule = rule or summary["selection"]["rule"]
        sources.append(str(summary_path.relative_to(PROJECT_DIR)))
    selected = _select(rows, rule, complete=True)
    plan_candidates, selection_record, grid_edges = [], {}, []
    lrs = sorted({row["candidate"]["lr"] for row in rows})
    for group, chosen in selected["groups"].items():
        optimizer = json.loads(group)["optimizer"]
        lr = chosen["selected"]["lr"]
        plan_candidates.append({"training.optimizer": optimizer, "training.lr": lr})
        selection_record[optimizer] = {
            "selected_lr": lr,
            "tied_lrs": sorted(c["lr"] for c in chosen["tied_candidates"]),
            "mean_validation_accuracy": chosen["selection_metric_mean"],
        }
        if lr in (lrs[0], lrs[-1]):
            grid_edges.append(f"{optimizer} lr={lr}")
    if task in INHERITED_LRS:
        source_task, inherited = INHERITED_LRS[task]
        source_path = PROJECT_DIR / "results" / f"selected_lr_{source_task}.json"
        source = json.loads(source_path.read_text())
        for optimizer in inherited:
            lr = source[optimizer]["selected_lr"]
            plan_candidates.append({"training.optimizer": optimizer, "training.lr": lr})
            selection_record[optimizer] = {
                "selected_lr": lr,
                "inherited_from": str(source_path.relative_to(PROJECT_DIR)),
            }
    selection_record["_grid_edge_warnings"] = grid_edges
    selection_record["_source"] = sources
    selection_record["_pooled_lr_grid"] = lrs
    (PROJECT_DIR / "results").mkdir(exist_ok=True)
    (PROJECT_DIR / "results" / f"selected_lr_{task}.json").write_text(
        json.dumps(selection_record, indent=2) + "\n"
    )
    fixed = {
        "dtype": "float32",
        "dataset.name": name,
        "dataset.classes": classes,
        "dataset.validation_fraction": 0.0,
        "dataset.max_train_samples": None,
        "dataset.max_test_samples": None,
        "federated.num_clients": 6,
        "training.steps": 200,
        "training.eval_every": 5,
    }
    fixed.update(TASK_FIXED_OVERRIDES.get(task, {}))
    return {
        "sweep_id": f"final_{task}",
        "purpose": f"Final comparison on {name} ({task}): each optimizer at its validation-selected lr, 5 paired seeds",
        "fixed": fixed,
        "candidates": plan_candidates,
        "seeds": FINAL_SEEDS,
        "workers": workers,
        "max_attempts": 2,
        "report_metrics": REPORT_METRICS,
        "selection": None,
    }


if __name__ == "__main__":
    task_name = sys.argv[1]
    plan = build_plan(task_name)
    out = PROJECT_DIR / "configs" / "sweeps" / f"final_{task_name}.json"
    out.write_text(json.dumps(plan, indent=2) + "\n")
    record = json.loads(
        (PROJECT_DIR / "results" / f"selected_lr_{task_name}.json").read_text()
    )
    print(f"wrote {out.relative_to(PROJECT_DIR)}")
    print(json.dumps(record, indent=2))
