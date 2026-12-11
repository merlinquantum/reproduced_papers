"""Merge the shards of one sharded sweep and check coverage against the plan.

Every shard of a ``noise_size_scaling`` or ``photonic_stride_accuracy`` sweep is launched from the same config
with a different ``--shard i/n``. This script rebuilds the full planned
candidate list from the first shard's ``config_snapshot.json`` (shard removed),
reads every shard's ``sweep_status.json`` and candidate ``metrics.json``, and
declares ``COMPLETE SWEEP`` only when the completed run IDs equal the planned
ones exactly, with no duplicates and only finite metrics. It writes
``merged_records.csv`` and ``merged_summary.json`` to ``--out``.

Usage (from the repository root)::

    python papers/flexible_QCNN/utils/merge_shards.py \
        --sweeps papers/flexible_QCNN/outdir/run_A papers/flexible_QCNN/outdir/run_B ... \
        --out papers/flexible_QCNN/outdir/merged_noise_merlin
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from copy import deepcopy
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
for import_root in (PROJECT_DIR.parents[1], PROJECT_DIR):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

from lib.runner import _summarize, candidate_run_id, expand_candidates  # noqa: E402

# Metric checked for finiteness and summarised, and the grouping keys, per experiment.
_METRIC_AND_KEYS = {
    "noise_size_scaling": (
        "test_accuracy",
        ("pair", "model", "size", "parameters", "sigma"),
    ),
    "photonic_stride_accuracy": ("accuracy", ("pair", "stride", "model", "split")),
}


def merge(sweep_dirs: list[Path]) -> dict:
    """Return the merged records and a coverage report for the given shards."""
    snapshot = json.loads((sweep_dirs[0] / "config_snapshot.json").read_text())
    plan_cfg = deepcopy(snapshot)
    plan_cfg.setdefault("sweep", {})["shard"] = None
    planned = {candidate_run_id(c) for c in expand_candidates(plan_cfg)}

    completed: dict[str, Path] = {}
    duplicates, not_completed, shards = [], [], []
    for sweep_dir in sweep_dirs:
        status = json.loads((sweep_dir / "sweep_status.json").read_text())
        other = json.loads((sweep_dir / "config_snapshot.json").read_text())
        for key in ("experiment", "variant", "noise", "model", "training", "seeds"):
            if other.get(key) != snapshot.get(key):
                raise ValueError(f"{sweep_dir} differs from {sweep_dirs[0]} in {key!r}")
        shards.append(
            {
                "sweep_dir": str(sweep_dir),
                "shard": status.get("shard"),
                "status": status["status"],
                "code": status["code"],
                "expected_runs": status["expected_runs"],
            }
        )
        for entry in status["runs"]:
            run_status = json.loads((sweep_dir / entry["run_status"]).read_text())
            if run_status["status"] != "COMPLETED":
                not_completed.append(entry["run_id"])
                continue
            if entry["run_id"] in completed:
                duplicates.append(entry["run_id"])
            completed[entry["run_id"]] = sweep_dir / entry["metrics_path"]

    metric, keys = _METRIC_AND_KEYS[snapshot["experiment"]]
    records, non_finite = [], []
    for run_id, metrics_path in sorted(completed.items()):
        for record in json.loads(metrics_path.read_text())["records"]:
            if not math.isfinite(record[metric]):
                non_finite.append(run_id)
            records.append({**record, "run_id": run_id})

    missing = sorted(planned - set(completed))
    unplanned = sorted(set(completed) - planned)
    complete = not (missing or unplanned or duplicates or non_finite)
    return {
        "experiment": snapshot["experiment"],
        "variant": snapshot["variant"],
        "verdict": "COMPLETE SWEEP" if complete else "PARTIAL SWEEP",
        "planned_runs": len(planned),
        "completed_runs": len(completed),
        "missing": missing,
        "unplanned": unplanned,
        "duplicates": duplicates,
        "not_completed": not_completed,
        "non_finite": non_finite,
        "shards": shards,
        "summary": _summarize(records, keys, metric),
        "records": records,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sweeps", nargs="+", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    merged = merge(args.sweeps)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "merged_summary.json").write_text(json.dumps(merged, indent=2) + "\n")
    columns = sorted({key for record in merged["records"] for key in record})
    with (args.out / "merged_records.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(merged["records"])
    print(
        f"{merged['verdict']}: {merged['completed_runs']}/{merged['planned_runs']} runs; "
        f"missing={len(merged['missing'])} duplicates={len(merged['duplicates'])} "
        f"unplanned={len(merged['unplanned'])} not_completed={len(merged['not_completed'])} "
        f"non_finite={len(merged['non_finite'])}"
    )
    return 0 if merged["verdict"] == "COMPLETE SWEEP" else 1


if __name__ == "__main__":
    raise SystemExit(main())
