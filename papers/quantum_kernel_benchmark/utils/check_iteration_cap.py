"""Sensitivity of the reported scores to the libsvm iteration cap.

For studies of a finished sweep whose refitted best model hit the cap, refit
the same hyperparameters with several caps and report train and test scores.
This answers whether a libsvm iteration cap (not part of the paper) changes the
reported numbers.

Example::

    python papers/quantum_kernel_benchmark/utils/check_iteration_cap.py \\
        --sweep-dir papers/quantum_kernel_benchmark/outdir/<sweep> \\
        --out papers/quantum_kernel_benchmark/results/iteration_cap_check.csv
"""

from __future__ import annotations

import argparse
import copy
import sys
import time
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = PROJECT_DIR.parents[1]
for path in (REPO_ROOT, PROJECT_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import pandas as pd  # noqa: E402
from lib.circuits import build_encoding_circuit  # noqa: E402
from lib.data import expand_dataset_configs, load_dataset  # noqa: E402
from lib.hpo import StudySpec, _final_metrics  # noqa: E402
from lib.kernels import KernelSpec  # noqa: E402
from lib.runner import resolve_seeds  # noqa: E402

from runtime_lib.config import deep_update, load_config  # noqa: E402


def main(argv: list[str] | None = None) -> None:
    """Refit capped models with different iteration caps."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--sweep-dir", type=Path, required=True)
    parser.add_argument("--config", required=True, help="Config the sweep used")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--caps", type=int, nargs="+", required=True)
    parser.add_argument("--max-studies-per-group", type=int, required=True)
    args = parser.parse_args(argv)

    cfg = deep_update(
        load_config(PROJECT_DIR / "configs" / "defaults.json"),
        load_config(PROJECT_DIR / args.config),
    )
    seeds = resolve_seeds(cfg["seeds"])
    data_root = (PROJECT_DIR / cfg["data_root"]).resolve()
    datasets = {}
    for entry in expand_dataset_configs(cfg["datasets"]):
        dataset = load_dataset(entry, data_root, seeds["split"])
        datasets[dataset.name] = dataset

    table = pd.read_csv(args.sweep_dir / "results.csv")
    capped = table[table["final_fit_hit_iteration_cap"] & table["circuit"].notna()]
    # Deterministic sample: the first studies of each task / kernel group.
    capped = (
        capped.sort_values("study_index")
        .groupby(["task", "kernel"])
        .head(args.max_studies_per_group)
    )
    rows = []
    for _, row in capped.iterrows():
        dataset = datasets[row["dataset"]]
        kernel = KernelSpec(
            row["kernel"],
            None if pd.isna(row["outer_kernel"]) else row["outer_kernel"],
            None if pd.isna(row["measurement"]) else row["measurement"],
        )
        spec = StudySpec(
            dataset,
            row["circuit"],
            int(row["num_layers"]),
            int(row["num_qubits"]),
            kernel,
            row["method"],
        )
        sampled = {
            column[len("param_") :]: row[column]
            for column in table.columns
            if column.startswith("param_") and pd.notna(row[column])
        }
        encoding = build_encoding_circuit(
            spec.circuit,
            spec.num_qubits,
            dataset.num_features,
            spec.num_layers,
            seeds["parameter"],
        )
        primary = "roc_auc" if dataset.task == "classification" else "mse"
        for cap in args.caps:
            hpo_cfg = copy.deepcopy(cfg["hpo"])
            hpo_cfg["svr_max_iter"] = cap
            hpo_cfg["svc_max_iter"] = cap
            started = time.perf_counter()
            metrics, _ = _final_metrics(
                spec, sampled, encoding, hpo_cfg, seeds["svc"], "cpu"
            )
            rows.append(
                {
                    "study_id": row["study_id"],
                    "task": dataset.task,
                    "kernel": row["kernel"],
                    "method": row["method"],
                    "C": sampled["C"],
                    "cap": cap,
                    "hit_cap": metrics["final_fit_hit_iteration_cap"],
                    "train": metrics[f"{primary}_train"],
                    "test": metrics[f"{primary}_test"],
                    "fit_seconds": time.perf_counter() - started,
                }
            )
    result = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.out, index=False)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_rows", 300)
    wide = result.pivot_table(
        index=["task", "kernel", "study_id", "C"], columns="cap", values="test"
    )
    print(wide.to_string(float_format=lambda v: f"{v:.4g}"))
    print(result.groupby(["task", "cap"])[["hit_cap", "fit_seconds"]].mean())


if __name__ == "__main__":
    main()
