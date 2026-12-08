"""Recompute selection rankings from raw per-run metrics (independent of summary.json).

Usage: python utils/verify_selection.py <sweep_dir> [<metric>]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from aggregate_sweep import get_metric, load_completed_runs  # noqa: E402


def main() -> None:
    sweep_dir = Path(sys.argv[1])
    metric = sys.argv[2] if len(sys.argv) > 2 else "final_validation.accuracy[-1]"
    plan = json.loads((sweep_dir / "plan.json").read_text(encoding="utf-8"))
    _, runs = load_completed_runs(sweep_dir)
    for group, names in (plan["selection"] or {"groups": {}})["groups"].items():
        rows = sorted(
            (
                (
                    float(
                        np.mean(
                            [
                                get_metric(m, metric)
                                for (c, _), m in runs.items()
                                if c == n
                            ]
                        )
                    ),
                    n,
                )
                for n in names
            ),
            reverse=True,
        )
        best = rows[0][0]
        tied = [n for v, n in rows if best - v <= plan["selection"]["tie_tolerance"]]
        print(
            f"{group}: "
            + ", ".join(f"{n}={v:.6f}" for v, n in rows)
            + f" | within tolerance of best: {tied}"
        )


if __name__ == "__main__":
    main()
