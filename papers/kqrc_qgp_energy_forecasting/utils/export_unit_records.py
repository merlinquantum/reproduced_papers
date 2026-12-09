"""Curate per-unit, per-seed forecast records from completed runs into ``results/``.

``outdir/`` is not committed, but the notebook must show individual seeds and units. This copies
the scientific fields of every record unchanged (no recomputation) and lists the source runs.

Usage (from the paper folder)::

    python utils/export_unit_records.py --run-dir outdir/run_A [--run-dir outdir/run_B:_suffix] \
        --name c1_unit_records
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from summarize_results import _load

PAPER_DIR = Path(__file__).resolve().parents[1]
KEEP = (
    "experiment",
    "triplet",
    "group",
    "window",
    "window_start",
    "model",
    "model_seed",
    "customer_index",
    "customer_position",
    "customer_id",
    "mae",
    "mse",
    "abs_error_per_horizon",
    "prediction_kwh",
    "target_kwh",
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", action="append", required=True)
    parser.add_argument("--name", required=True)
    args = parser.parse_args()
    loaded = [_load(spec) for spec in args.run_dir]
    rows = [
        {k: r[k] for k in KEEP if k in r} for _, records, _ in loaded for r in records
    ]
    out = {
        "note": "records copied unchanged from the source runs (substitute-data, simulator)",
        "sources": [s for _, _, s in loaded],
        "n_records": len(rows),
        "records": rows,
    }
    path = PAPER_DIR / "results" / f"{args.name}.json"
    path.write_text(json.dumps(out) + "\n", encoding="utf-8")
    print(f"wrote {path.as_posix()} ({len(rows)} records)")


if __name__ == "__main__":
    main()
