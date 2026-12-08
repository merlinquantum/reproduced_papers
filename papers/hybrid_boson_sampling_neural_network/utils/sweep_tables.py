"""Verify sweep coverage and write the full candidate result table of each sweep.

Usage (from the paper folder)::

    python utils/sweep_tables.py outdir/run_A outdir/run_B ...

For every sweep directory this script:

- compares planned runs (``expected_runs``) with completed runs whose metrics are
  readable and finite, and reports missing, invalid and duplicate runs;
- writes ``candidates.csv`` (one row per grid point, mean and std over repetitions,
  at full precision) into the sweep directory and into
  ``results/sweeps/<config name>.csv``;
- prints ``COMPLETE SWEEP`` or ``PARTIAL SWEEP``.

All sweeps here are reporting sweeps: every grid point is a reported value and no
candidate is selected, so no winner is computed.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

# Paper folder (for ``lib``) and repository root (for ``runtime_lib``).
sys.path[:0] = [str(Path(__file__).resolve().parents[i]) for i in (1, 3)]

from lib.reporting import (  # noqa: E402
    RESULTS_DIR,
    scope_label,
    sweep_metrics,
    verify_sweep,
)


def candidate_rows(summary: list[dict]) -> tuple[list[str], list[dict]]:
    """Flatten summary rows: keep scalar fields, drop per-repetition value lists."""
    rows = []
    for row in summary:
        flat = {}
        for key, value in row.items():
            if key.endswith("_values") or key == "repetitions":
                continue
            flat[key] = "|".join(map(str, value)) if isinstance(value, list) else value
        rows.append(flat)
    columns = list(dict.fromkeys(key for row in rows for key in row))
    return columns, rows


def write_table(sweep_dir: Path) -> dict:
    """Verify one sweep and write its candidate table; return the coverage report."""
    report = verify_sweep(sweep_dir)
    columns, rows = candidate_rows(sweep_metrics(sweep_dir)["summary"])
    targets = [sweep_dir / "candidates.csv"]
    (RESULTS_DIR / "sweeps").mkdir(parents=True, exist_ok=True)
    targets.append(RESULTS_DIR / "sweeps" / f"{report['config_name']}.csv")
    for target in targets:
        with target.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)
    report["rows"] = len(rows)
    report["scope"] = scope_label(sweep_dir)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("sweep_dirs", nargs="+", type=Path)
    args = parser.parse_args(argv)
    incomplete = 0
    for sweep_dir in args.sweep_dirs:
        report = write_table(sweep_dir)
        verdict = "COMPLETE SWEEP" if report["complete"] else "PARTIAL SWEEP"
        incomplete += not report["complete"]
        print(
            f"{sweep_dir.name} {report['config_name']}: {verdict} "
            f"({report['observed']}/{report['expected']} runs, {report['rows']} grid "
            f"points, scope {report['scope']}; missing {report['missing']}, invalid "
            f"{report['invalid']}, duplicates {report['duplicates']})"
        )
    return 1 if incomplete else 0


if __name__ == "__main__":
    raise SystemExit(main())
