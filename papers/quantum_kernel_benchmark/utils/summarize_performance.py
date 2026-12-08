"""Summarize performance-grid sweeps (paper Figs. 4 and 8).

Reads every finished study row (``results.jsonl``) of one or more sweep
directories written by ``utils/run_shards.py``, checks that each seed offset
found is complete for the configuration (every planned study finished exactly
once, possibly spread over several directories: a cancelled sweep reused by a
later one, CPU and GPU jobs sharing a claims directory) and applies the
aggregation declared in the sweep plan:

* paper rule (Fig. 4): per dataset, model and circuit, the layer count with
  the best *test* score;
* fair rule: per dataset, model and circuit, the layer count with the best
  cross-validation objective.

Outputs (written to ``--out-dir`` and copied next to the first sweep):

``<label>_per_circuit.csv``
    One row per seed, dataset, model, circuit and rule.
``<label>_model_summary.csv``
    Median and quartiles over circuits (and seeds) per dataset and model, plus
    the classical baselines.
``<label>_circuit_summary.csv``
    Median over datasets per circuit and model (Fig. 8 style).
``<label>_iteration_cap.csv``
    Share of trials that hit the libsvm iteration cap, per method and kernel.

Example::

    python papers/quantum_kernel_benchmark/utils/summarize_performance.py \\
        --config configs/performance_grid_reduced.json \\
        --sweep-dir papers/quantum_kernel_benchmark/outdir/sweep_reduced_offset0 \\
        --out-dir papers/quantum_kernel_benchmark/results --label reduced_grid
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = PROJECT_DIR.parents[1]
for path in (REPO_ROOT, PROJECT_DIR, PROJECT_DIR / "utils"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from lib.work_sharing import collect_finished_rows  # noqa: E402
from sweep_coverage import coverage  # noqa: E402

from runtime_lib.config import deep_update, load_config  # noqa: E402

MODEL_KEYS = [
    "seed_offset",
    "dataset",
    "family",
    "variable",
    "task",
    "kernel",
    "method",
]


def load_config_with_defaults(config: str) -> dict:
    """Resolve a sweep config (relative to the paper folder) over the defaults."""
    return deep_update(
        load_config(PROJECT_DIR / "configs" / "defaults.json"),
        load_config(PROJECT_DIR / config),
    )


def load_sweeps(sweep_dirs: list[Path], cfg: dict) -> pd.DataFrame:
    """Load the finished studies of one configuration from several sweeps.

    Parameters
    ----------
    sweep_dirs : list of pathlib.Path
        Sweep directories; together they must hold every planned study of
        each seed offset they contain exactly once.
    cfg : dict
        Resolved configuration the sweeps ran (defaults plus sweep config).

    Returns
    -------
    pandas.DataFrame
        All study rows with ``primary`` (test score) and ``higher_is_better``.

    Raises
    ------
    ValueError
        If no row is found, a seed offset is incomplete, has duplicated or
        extra studies, or a primary metric is not finite.
    """
    rows = collect_finished_rows(sweep_dirs)
    if not rows:
        raise ValueError(f"No finished study in {[str(d) for d in sweep_dirs]}.")
    table = pd.DataFrame(rows).drop(columns="_source")
    for seed_offset in sorted(int(v) for v in table["seed_offset"].unique()):
        report = coverage(cfg, sweep_dirs, seed_offset, None)
        rows_of_offset = int((table["seed_offset"] == seed_offset).sum())
        if not report["complete"] or rows_of_offset != report["planned_studies"]:
            raise ValueError(
                f"Seed offset {seed_offset} is not complete: "
                f"{report['finished_studies']} of {report['planned_studies']} "
                f"studies, {rows_of_offset} rows, "
                f"{len(report['duplicated_study_indices'])} duplicated."
            )
    table = table.sort_values(["seed_offset", "study_index"], ignore_index=True)
    # Rows only carry the metrics of their own task; a sweep with one task
    # has no column for the other.
    for column in ("mse_test", "mse_train", "roc_auc_test", "roc_auc_train"):
        if column not in table:
            table[column] = float("nan")
    regression = table["task"] == "regression"
    table["primary"] = table["mse_test"].where(regression, table["roc_auc_test"])
    table["primary_train"] = table["mse_train"].where(
        regression, table["roc_auc_train"]
    )
    table["higher_is_better"] = ~regression
    if not np.isfinite(table["primary"].to_numpy(dtype=float)).all():
        raise ValueError("Non-finite primary metric in the merged results.")
    return table


def select_layers(table: pd.DataFrame) -> pd.DataFrame:
    """Apply the paper rule and the fair rule to the quantum studies.

    Parameters
    ----------
    table : pandas.DataFrame
        Output of :func:`load_sweeps`.

    Returns
    -------
    pandas.DataFrame
        One row per seed, dataset, model, circuit and rule with the selected
        layer count and its test score.
    """
    quantum = table[table["circuit"].notna()].copy()
    # Sign-flip so that "best" is always the maximum.
    quantum["test_signed"] = quantum["primary"].where(
        quantum["higher_is_better"], -quantum["primary"]
    )
    rows = []
    for keys, group in quantum.groupby(MODEL_KEYS + ["circuit"]):
        for rule, column in (
            ("paper_best_test", "test_signed"),
            ("fair_best_cv", "cv_objective"),
        ):
            chosen = group.loc[group[column].idxmax()]
            rows.append(
                {
                    **dict(zip(MODEL_KEYS + ["circuit"], keys)),
                    "rule": rule,
                    "num_layers": int(chosen["num_layers"]),
                    "primary": chosen["primary"],
                    "primary_train": chosen["primary_train"],
                    "feature_width": chosen["feature_width"],
                }
            )
    return pd.DataFrame(rows)


def model_summary(selected: pd.DataFrame, table: pd.DataFrame) -> pd.DataFrame:
    """Describe each model's distribution over circuits and seeds."""
    keys = ["family", "variable", "dataset", "task", "kernel", "method", "rule"]
    grouped = selected.groupby(keys)["primary"]
    summary = grouped.agg(
        n="count",
        median="median",
        q25=lambda v: v.quantile(0.25),
        q75=lambda v: v.quantile(0.75),
        minimum="min",
        maximum="max",
    ).reset_index()
    classical = table[table["circuit"].isna()]
    baseline = (
        classical.groupby(
            ["family", "variable", "dataset", "task", "kernel", "method"]
        )["primary"]
        .agg(n="count", median="median", minimum="min", maximum="max")
        .reset_index()
    )
    baseline["rule"] = "single_configuration"
    baseline["q25"] = baseline["median"]
    baseline["q75"] = baseline["median"]
    return pd.concat([summary, baseline], ignore_index=True).sort_values(
        ["task", "family", "variable", "rule", "kernel", "method"]
    )


def circuit_summary(selected: pd.DataFrame) -> pd.DataFrame:
    """Median test score per circuit, model and family (paper Fig. 8)."""
    keys = ["task", "family", "kernel", "method", "rule", "circuit"]
    return (
        selected.groupby(keys)["primary"]
        .agg(n="count", median="median", minimum="min", maximum="max")
        .reset_index()
    )


def iteration_cap_summary(table: pd.DataFrame) -> pd.DataFrame:
    """Share of trials and of final fits that hit the libsvm iteration cap."""
    grouped = table.groupby(["task", "method", "kernel"])
    summary = grouped.agg(
        studies=("study_id", "count"),
        trials=("n_trials", "sum"),
        trials_hit_cap=("n_trials_hit_iteration_cap", "sum"),
        final_fits_hit_cap=("final_fit_hit_iteration_cap", "sum"),
        failed_trials=("n_trials_failed", "sum"),
        wall_seconds=("wall_seconds", "sum"),
    ).reset_index()
    summary["share_trials_hit_cap"] = summary["trials_hit_cap"] / summary["trials"]
    return summary


def main(argv: list[str] | None = None) -> None:
    """Write the summary tables."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--config", required=True, help="Sweep config relative to the paper folder"
    )
    parser.add_argument("--sweep-dir", type=Path, nargs="+", required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--label", required=True, help="File name prefix")
    args = parser.parse_args(argv)

    table = load_sweeps(args.sweep_dir, load_config_with_defaults(args.config))
    selected = select_layers(table)
    outputs = {
        "per_circuit": selected,
        "model_summary": model_summary(selected, table),
        "circuit_summary": circuit_summary(selected),
        "iteration_cap": iteration_cap_summary(table),
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, frame in outputs.items():
        path = args.out_dir / f"{args.label}_{name}.csv"
        frame.to_csv(path, index=False)
        shutil.copy(path, args.sweep_dir[0] / path.name)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_rows", 200)
    summary = outputs["model_summary"]
    columns = ["dataset", "kernel", "method", "rule", "n", "median", "q25", "q75"]
    print(summary[columns].to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    print(outputs["iteration_cap"].to_string(index=False))


if __name__ == "__main__":
    main()
