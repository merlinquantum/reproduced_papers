"""Constrained candidate selection from raw per-run metrics of one sweep.

Keeps the candidates whose seed-mean validation fidelity to the full-depth
state meets the thresholds, then ranks them by seed-mean validation accuracy
of the full-depth model.

Usage: python utils/select_constrained.py <sweep_dir> --min-fidelity 0.90 0.95
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from aggregate_sweep import get_metric, load_completed_runs  # noqa: E402


def candidate_means(runs: dict, candidate: str, metrics: list[str]) -> list[float]:
    """Return the seed-mean of each metric path for one candidate."""
    rows = [m for (name, _), m in runs.items() if name == candidate]
    if not rows:
        raise KeyError(f"No completed runs for {candidate}")
    return [float(np.mean([get_metric(m, path) for m in rows])) for path in metrics]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("sweep_dir", type=Path)
    parser.add_argument(
        "--min-fidelity",
        type=float,
        nargs="+",
        required=True,
        help="Thresholds for depths 1..L-1",
    )
    parser.add_argument("--tie-tolerance", type=float, default=0.01)
    args = parser.parse_args()
    plan = json.loads((args.sweep_dir / "plan.json").read_text(encoding="utf-8"))
    _, runs = load_completed_runs(args.sweep_dir)
    fidelity_paths = [
        f"final_validation.fidelity_to_full[{d}]" for d in range(len(args.min_fidelity))
    ]
    table = []
    for candidate in (c["name"] for c in plan["candidates"]):
        fidelities = candidate_means(runs, candidate, fidelity_paths)
        (accuracy,) = candidate_means(
            runs, candidate, ["final_validation.accuracy[-1]"]
        )
        feasible = all(f >= t for f, t in zip(fidelities, args.min_fidelity))
        table.append((feasible, accuracy, candidate, fidelities))
    table.sort(key=lambda row: (row[0], row[1]), reverse=True)
    for feasible, accuracy, candidate, fidelities in table:
        print(
            f"{'OK ' if feasible else '-- '}{candidate:32s} val_acc_L={accuracy:.4f} val_fid={[round(f, 4) for f in fidelities]}"
        )
    feasible_rows = [row for row in table if row[0]]
    if not feasible_rows:
        print("SELECTED: none (no candidate meets the fidelity constraint)")
        return
    best = feasible_rows[0][1]
    tied = [row[2] for row in feasible_rows if best - row[1] <= args.tie_tolerance]
    print(f"SELECTED (best feasible): {feasible_rows[0][2]} | within tolerance: {tied}")


if __name__ == "__main__":
    main()
