"""Build the Phase 03 statistics table (markdown) from run ``metrics.json`` files.

Usage (from the paper folder)::

    .venv/bin/python utils/summarize_results.py outdir/run_A outdir/run_B ... > results/summary.md

Values are read from the structured artifacts at full precision and reported as
mean ± sample std with a 95% normal-approximation CI half-width and n (seeds,
instances or repeats, as stated per row). Paper values come from
``lib.plotting.PAPER_TARGETS``. Also writes ``results/summary.json``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lib.plotting import comparison_table, load_metrics  # noqa: E402

UNIT = {
    "E1": "seeds",
    "E2": "seeds",
    "E3": "seeds",
    "E6": "instances",
    "E7": "repeats",
    "E8": "seeds",
    "E9": "seeds",
    "E10": "seeds",
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dirs", nargs="+", type=Path)
    parser.add_argument(
        "--results", type=Path, default=Path(__file__).resolve().parents[1] / "results"
    )
    args = parser.parse_args()
    runs: dict = {}
    for run_dir in args.run_dirs:
        metrics = load_metrics(run_dir)
        metrics["_run"] = run_dir.name
        if metrics["experiment"] == "regression" and "regression" in runs:
            runs.setdefault("regression_extra", []).append(metrics)
        else:
            runs[metrics["experiment"]] = metrics
    rows = comparison_table(runs)
    lines = [
        "| Exp | Metric | Paper | Reproduced (mean) | 95% CI ± | n | Run variant |",
        "|---|---|---|---|---|---|---|",
    ]
    for row in rows:
        if row["reproduced_mean"] is None:
            lines.append(
                f"| {row['experiment']} | {row['metric']} | {row['paper']} | pending | | | |"
            )
            continue
        unit = UNIT.get(row["experiment"], "")
        lines.append(
            f"| {row['experiment']} | {row['metric']} | {row['paper']}"
            f"{' (qualitative)' if row['paper_source'] == 'qualitative' else ''} | {row['reproduced_mean']:.4f} | "
            f"{row['reproduced_ci95']:.4f} | {row['n']} {unit} | {row['run_variant']} |"
        )
    text = "\n".join(lines)
    print(text)
    args.results.mkdir(parents=True, exist_ok=True)
    (args.results / "summary.json").write_text(
        json.dumps(
            {"runs": [str(p) for p in args.run_dirs], "rows": rows},
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
