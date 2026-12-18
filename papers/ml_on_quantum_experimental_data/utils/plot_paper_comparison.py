"""Plot headline metrics of this reproduction against the paper's reported values.

Usage (from the paper folder)::

    .venv/bin/python utils/plot_paper_comparison.py outdir/run_A outdir/run_B ... [--results results]

Pass one run per experiment family (regression runs may be several: E1, E2, E3).
Writes ``results/paper_comparison.png`` and ``results/paper_comparison.json``;
metrics with no run passed are drawn as "pending".
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lib.plotting import (  # noqa: E402
    comparison_table,
    load_metrics,
    plot_paper_comparison,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dirs", nargs="+", type=Path)
    parser.add_argument(
        "--results", type=Path, default=Path(__file__).resolve().parents[1] / "results"
    )
    args = parser.parse_args()
    runs: dict = {}
    sources = []
    for run_dir in args.run_dirs:
        metrics = load_metrics(run_dir)
        sources.append(
            {
                "run": str(run_dir),
                "experiment": metrics["experiment"],
                "variant": metrics.get("variant"),
            }
        )
        if metrics["experiment"] == "regression" and "regression" in runs:
            runs.setdefault("regression_extra", []).append(metrics)
        else:
            runs[metrics["experiment"]] = metrics
    rows = comparison_table(runs)
    preliminary = any(
        "reduced" in str(s["variant"]) or "smoke" in str(s["variant"]) for s in sources
    )
    scope = (
        ("preliminary (includes reduced/smoke runs) · " if preliminary else "")
        + "substitute-data (V4, simulated noise model calibrated to the paper's hardware) · runs: "
        + ", ".join(Path(s["run"]).name for s in sources)
    )
    args.results.mkdir(parents=True, exist_ok=True)
    fig = plot_paper_comparison(rows, scope)
    fig.savefig(args.results / "paper_comparison.png")
    (args.results / "paper_comparison.json").write_text(
        json.dumps(
            {"scope": scope, "runs": sources, "rows": rows},
            indent=2,
            ensure_ascii=False,
        )
    )
    print(args.results / "paper_comparison.png")


if __name__ == "__main__":
    main()
