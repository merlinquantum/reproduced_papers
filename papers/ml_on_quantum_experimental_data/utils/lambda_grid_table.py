"""Full E3 ridge-λ grid table (Fig. S8) from a ``regression`` run with ``lambda_sweep``.

Usage (from the paper folder)::

    .venv/bin/python utils/lambda_grid_table.py outdir/<e3 run>

Writes ``results/e3_lambda_grid.md`` and ``results/e3_lambda_grid.json``: test and
validation RMSE (mean ± 95% CI over seeds) for every kernel × λ candidate. E3 is a
reported analysis over the whole grid; no candidate is selected.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np


def _summary(values: list[float]) -> dict:
    """Mean, sample std (ddof=1), and 95% CI half-width (1.96·std/√n)."""
    array = np.asarray(values, dtype=float)
    if not np.all(np.isfinite(array)):
        raise ValueError(f"non-finite RMSE in {values}")
    std = float(array.std(ddof=1)) if array.size > 1 else 0.0
    return {
        "mean": float(array.mean()),
        "ci95": 1.96 * std / math.sqrt(array.size),
        "n": int(array.size),
    }


def build_table(metrics: dict, expected_seeds: int) -> dict:
    """Aggregate every (kernel, λ) candidate across seeds.

    Parameters
    ----------
    metrics : dict
        Parsed ``metrics.json`` of an E3 run.
    expected_seeds : int
        Number of seeds in the run's config snapshot.

    Returns
    -------
    dict
        ``{kernel: {lambda: {"test": summary, "validation": summary}}}``.

    Raises
    ------
    ValueError
        If a seed is missing a candidate or the seed count differs from the plan.
    """
    per_seed = metrics["per_seed"]
    if len(per_seed) != expected_seeds:
        raise ValueError(f"{len(per_seed)} seeds observed, {expected_seeds} expected")
    grid = per_seed[0]["lambda_sweep"]
    table = {}
    for kernel, by_lambda in grid.items():
        table[kernel] = {}
        for ridge in sorted(by_lambda, key=float):
            test = [
                seed["lambda_sweep"][kernel][ridge]["test_rmse"] for seed in per_seed
            ]
            validation = [
                seed["lambda_sweep"][kernel][ridge]["validation_rmse"]
                for seed in per_seed
            ]
            table[kernel][ridge] = {
                "test": _summary(test),
                "validation": _summary(validation),
            }
    return table


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dir", type=Path)
    parser.add_argument(
        "--results", type=Path, default=Path(__file__).resolve().parents[1] / "results"
    )
    args = parser.parse_args()
    status = json.loads((args.run_dir / "run_status.json").read_text())
    if status["status"] != "COMPLETED":
        raise RuntimeError(f"{args.run_dir} is {status['status']}")
    snapshot = json.loads((args.run_dir / "config_snapshot.json").read_text())
    metrics = json.loads((args.run_dir / "metrics.json").read_text())
    table = build_table(metrics, len(snapshot["seeds"]))

    kernels = list(table)
    lines = [
        f"E3 (Fig. S8) full ridge-λ grid, run `{args.run_dir.name}`, "
        f"N = {snapshot['data']['regression']['n_train']}, mitigated labels. "
        "Test RMSE vs ED, mean ± 95% CI over "
        f"{table[kernels[0]][next(iter(table[kernels[0]]))]['test']['n']}/"
        f"{len(snapshot['seeds'])} seeds. All candidates reported; none selected.",
        "",
        "| λ | " + " | ".join(kernels) + " |",
        "|---|" + "---|" * len(kernels),
    ]
    for ridge in table[kernels[0]]:
        cells = [
            f"{table[k][ridge]['test']['mean']:.4f} ± {table[k][ridge]['test']['ci95']:.4f}"
            for k in kernels
        ]
        lines.append(f"| {ridge} | " + " | ".join(cells) + " |")
    text = "\n".join(lines)
    print(text)
    args.results.mkdir(parents=True, exist_ok=True)
    (args.results / "e3_lambda_grid.md").write_text(text + "\n")
    (args.results / "e3_lambda_grid.json").write_text(
        json.dumps({"run": str(args.run_dir), "table": table}, indent=2)
    )


if __name__ == "__main__":
    main()
