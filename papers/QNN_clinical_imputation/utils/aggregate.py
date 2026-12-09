"""Aggregate imputation runs of several seeds into one summary table.

Reads the ``metrics.json`` of every given run directory and writes a JSON
summary: per method, the mean, standard deviation and median over seeds of the
per-seed AUC (mean over that seed's folds) and of the target-feature RMSE.
Values come only from structured metrics, never from logs.
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path


def summarize_runs(run_dirs: list[Path]) -> dict:
    """Summarize imputation metrics over seeds.

    Parameters
    ----------
    run_dirs : list[pathlib.Path]
        Run directories that each contain a ``metrics.json`` written by the
        ``imputation`` experiment.

    Returns
    -------
    dict
        ``seeds``, ``n_runs`` and ``methods``; each method maps to its
        per-seed values and their mean, sample standard deviation and median.

    Raises
    ------
    ValueError
        If a seed appears twice or the runs do not share the same methods.
    """
    per_seed: dict[int, dict] = {}
    for run_dir in run_dirs:
        metrics = json.loads(
            (Path(run_dir) / "metrics.json").read_text(encoding="utf-8")
        )
        if metrics["experiment"] != "imputation":
            raise ValueError(f"{run_dir} is not an imputation run")
        if metrics["seed"] in per_seed:
            raise ValueError(f"seed {metrics['seed']} appears in more than one run")
        per_seed[metrics["seed"]] = metrics
    seeds = sorted(per_seed)
    method_names = list(per_seed[seeds[0]]["summary"])
    for seed in seeds:
        if list(per_seed[seed]["summary"]) != method_names:
            raise ValueError(f"seed {seed} has different methods than seed {seeds[0]}")

    def statistics_of(values: list[float]) -> dict:
        return {
            "mean": statistics.fmean(values),
            "std": statistics.stdev(values) if len(values) > 1 else None,
            "median": statistics.median(values),
            "per_seed": values,
        }

    methods = {}
    for name in method_names:
        aucs = [per_seed[seed]["summary"][name]["auc_mean"] for seed in seeds]
        rmses = [per_seed[seed]["summary"][name]["target_rmse_mean"] for seed in seeds]
        methods[name] = {
            "auc": statistics_of(aucs),
            "target_rmse": None
            if any(v is None for v in rmses)
            else statistics_of(rmses),
        }
    targets = sorted(
        {fold["target_feature"] for seed in seeds for fold in per_seed[seed]["folds"]},
        key=str,
    )
    return {
        "seeds": seeds,
        "n_runs": len(seeds),
        "target_features": targets,
        "methods": methods,
    }


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "run_dirs", nargs="+", type=Path, help="run directories to aggregate"
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="summary JSON to write"
    )
    args = parser.parse_args()
    summary = summarize_runs(args.run_dirs)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
