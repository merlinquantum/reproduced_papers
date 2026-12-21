"""Apply the predeclared selection rule of the E3 tuning sweep (sweep S1; rule in README).

Rule (declared in ``configs/sweeps/e3_tuning.json`` before launch):

1. metric = ``final_exact_costs[cost]`` of every run (its own training cost,
   exact, final iterate);
2. mean over seeds per (optimizer candidate, cost), then mean over the two
   costs per optimizer candidate; direction minimize;
3. candidates within ``tie_tolerance`` (relative) of the lowest aggregate are
   tied; among ties the lower mean ``cumulative_shots`` (over all runs of the
   candidate) wins.

The script reads only structured artifacts (``sweep_spec.json``,
``sweep_status.json``, each run's ``run_status.json`` and ``metrics.json``),
checks coverage against the planned candidate x seed matrix, and writes
``tuning_selection.json`` and ``tuning_table.csv`` into the sweep directory.

Usage (repo root)::

    python papers/cost_function_barren_plateaus/utils/select_tuning.py \\
        --sweep-dir papers/cost_function_barren_plateaus/outdir/sweeps/<e3_tuning_...>
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import logging
import math
from pathlib import Path

logger = logging.getLogger("select_tuning")

COST_KEY = "autoencoder.cost"
TIE_TOLERANCE = 0.10


def _candidate_key(candidate: dict, keys: list[str]) -> tuple:
    return tuple(candidate[key] for key in keys)


def load_sweep_runs(sweep_dir: Path) -> tuple[dict, list[dict]]:
    """Return the sweep spec and one record per planned run with its metric.

    Raises
    ------
    ValueError
        If a run is duplicated or outside the planned matrix.
    """
    spec = json.loads((sweep_dir / "sweep_spec.json").read_text(encoding="utf-8"))
    status = json.loads((sweep_dir / "sweep_status.json").read_text(encoding="utf-8"))
    grid_keys = list(spec["grid"])
    planned = {
        (combo, seed)
        for combo in itertools.product(*(spec["grid"][key] for key in grid_keys))
        for seed in spec["seeds"]
    }
    records = []
    seen = set()
    for entry in status["runs"]:
        key = (_candidate_key(entry["candidate"], grid_keys), entry["seed"])
        if key not in planned:
            raise ValueError(f"Run {entry['run_key']} is not in the planned matrix")
        if key in seen:
            raise ValueError(f"Duplicate run for {key}")
        seen.add(key)
        record = {"key": key, "run_key": entry["run_key"], "valid": False}
        if entry["status"] == "COMPLETED":
            run_status = json.loads(
                (sweep_dir / entry["run_status"]).read_text(encoding="utf-8")
            )
            metrics = json.loads(
                (sweep_dir / entry["metrics_path"]).read_text(encoding="utf-8")
            )
            cost = entry["candidate"][COST_KEY]
            value = float(metrics["final_exact_costs"][cost])
            record.update(
                value=value,
                cumulative_shots=int(metrics["cumulative_shots"]),
                iterations=int(metrics["iterations"]),
                stop_reason=metrics["stop_reason"],
                valid=run_status["status"] == "COMPLETED" and math.isfinite(value),
            )
        records.append(record)
    missing = planned - seen
    for key in sorted(missing, key=str):
        records.append({"key": key, "run_key": None, "valid": False})
    return spec, records


def select(spec: dict, records: list[dict]) -> dict:
    """Aggregate per candidate and apply the tie rule."""
    grid_keys = list(spec["grid"])
    cost_index = grid_keys.index(COST_KEY)
    optimizer_keys = [key for key in grid_keys if key != COST_KEY]
    expected_per_candidate = len(spec["grid"][COST_KEY]) * len(spec["seeds"])
    groups: dict[tuple, list[dict]] = {}
    for record in records:
        combo, _seed = record["key"]
        optimizer_combo = tuple(v for i, v in enumerate(combo) if i != cost_index)
        groups.setdefault(optimizer_combo, []).append(record)

    rows = []
    for optimizer_combo, group in sorted(groups.items(), key=lambda item: str(item[0])):
        valid = [r for r in group if r["valid"]]
        complete = len(valid) == expected_per_candidate
        per_cost = {}
        for cost in spec["grid"][COST_KEY]:
            values = [r["value"] for r in valid if r["key"][0][cost_index] == cost]
            per_cost[cost] = sum(values) / len(values) if values else math.nan
        aggregate = sum(per_cost.values()) / len(per_cost) if complete else math.nan
        rows.append(
            {
                **dict(zip(optimizer_keys, optimizer_combo)),
                **{f"mean_final_{cost}": per_cost[cost] for cost in per_cost},
                "aggregate": aggregate,
                "mean_cumulative_shots": (
                    sum(r["cumulative_shots"] for r in valid) / len(valid)
                    if valid
                    else math.nan
                ),
                "valid_runs": len(valid),
                "expected_runs": expected_per_candidate,
                "status": "COMPLETE" if complete else "PARTIAL",
            }
        )

    complete_rows = [row for row in rows if row["status"] == "COMPLETE"]
    sweep_complete = len(complete_rows) == len(rows) and all(
        r["valid"] for r in records
    )
    if not complete_rows:
        return {"rows": rows, "sweep_complete": False, "selected": None, "tied": []}
    best = min(row["aggregate"] for row in complete_rows)
    tied = [
        row for row in complete_rows if row["aggregate"] <= best * (1 + TIE_TOLERANCE)
    ]
    selected = min(tied, key=lambda row: row["mean_cumulative_shots"])
    return {
        "rows": rows,
        "sweep_complete": sweep_complete,
        "lowest_aggregate": best,
        "tied": [{k: row[k] for k in optimizer_keys} for row in tied],
        "selected": {k: selected[k] for k in optimizer_keys},
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sweep-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    spec, records = load_sweep_runs(args.sweep_dir)
    result = select(spec, records)
    table_path = args.sweep_dir / "tuning_table.csv"
    with table_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(result["rows"][0]))
        writer.writeheader()
        writer.writerows(result["rows"])
    for row in result["rows"]:
        logger.info(json.dumps(row))
    logger.info(
        "SWEEP %s | lowest_aggregate=%s | tied=%s | selected=%s",
        "COMPLETE" if result["sweep_complete"] else "PARTIAL",
        result.get("lowest_aggregate"),
        result["tied"],
        result["selected"],
    )
    (args.sweep_dir / "tuning_selection.json").write_text(
        json.dumps(result, indent=2, sort_keys=True), encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
