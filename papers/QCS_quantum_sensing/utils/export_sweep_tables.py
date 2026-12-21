"""Export the full candidate table of each sweep to ``results/sweeps/`` (durable copy).

Usage::

    python papers/QCS_quantum_sensing/utils/export_sweep_tables.py <sweep_dir> [<sweep_dir> ...]

``outdir/`` is disposable, so README and LOG link to these exports instead. For each
sweep it reads ``summary.json`` (written and verified by ``utils/summarize_sweep.py``)
and ``plan.json`` and writes ``results/sweeps/<sweep_id>.md`` with: the declared
metric and selection rule, completeness, run counts, every candidate with every
metric (mean, sample std, n) and status. Values are copied at full precision into
``results/sweeps/<sweep_id>.json``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

PAPER_DIR = Path(__file__).resolve().parents[1]


def _cell(aggregate: dict) -> str:
    std = "—" if aggregate["std"] is None else f"{aggregate['std']:.2f}"
    return f"{aggregate['mean']:.2f} ± {std} (n = {aggregate['n']})"


def export(sweep_dir: Path, out_dir: Path) -> Path:
    """Write the Markdown and JSON tables of one sweep; return the Markdown path."""
    summary = json.loads((sweep_dir / "summary.json").read_text(encoding="utf-8"))
    plan = json.loads((sweep_dir / "plan.json").read_text(encoding="utf-8"))
    metrics = sorted(
        {m for row in summary["candidates"].values() for m in row["metrics"]}
    )
    lines = [
        f"# Sweep `{summary['sweep_id']}`",
        "",
        f"- Source directory (disposable): `{sweep_dir.relative_to(PAPER_DIR) if sweep_dir.is_relative_to(PAPER_DIR) else sweep_dir}`",
        f"- Purpose: {plan['purpose']}",
        f"- Declared metric: {plan['metric_declaration']}",
        f"- Selection rule: {json.dumps(plan['selection'])}",
        f"- Completeness: {'COMPLETE SWEEP' if summary['complete_sweep'] else 'PARTIAL SWEEP'}; "
        f"{summary['successful_runs']}/{summary['expected_runs']} runs; problems: {summary['problems'] or 'none'}",
        f"- Selected candidates: {summary['selected_candidates'] or 'none'} ({summary['selection_note']})",
        f"- Label: {summary.get('label')}",
        f"- Code: commit `{summary['code_commit']}`, paper code sha256 `{summary['paper_code_sha256'][:12]}…`",
        "- Values: mean ± sample std over seeds (n = seeds); errors in %.",
        "",
        "| Candidate | Runs | Status | " + " | ".join(metrics) + " |",
        "|---|---|---|" + "---|" * len(metrics),
    ]
    for name, row in summary["candidates"].items():
        cells = [
            _cell(row["metrics"][m]) if m in row["metrics"] else "—" for m in metrics
        ]
        lines.append(
            f"| {name} | {row['successful_runs']}/{row['expected_runs']} | {row['status']} | "
            + " | ".join(cells)
            + " |"
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    markdown = out_dir / f"{summary['sweep_id']}.md"
    markdown.write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out_dir / f"{summary['sweep_id']}.json").write_text(
        json.dumps({"plan": plan, "summary": summary}, indent=2) + "\n",
        encoding="utf-8",
    )
    return markdown


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("sweep_dirs", nargs="+", type=Path)
    args = parser.parse_args()
    for sweep_dir in args.sweep_dirs:
        print(export(sweep_dir.resolve(), PAPER_DIR / "results" / "sweeps"))


if __name__ == "__main__":
    main()
