"""Export one row per final run (system, optimizer, seed) to ``results/per_seed_e1.csv``.

The raw run folders under ``outdir/`` are disposable, so the notebook reads this
durable table to show individual seeds. Only COMPLETED runs of the final sweeps
(and the 15-seed extension) are exported.

Usage: ``python utils/export_per_seed.py``.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
SWEEPS = PROJECT_DIR / "outdir" / "sweeps"
SYSTEM_BY_SWEEP = {
    "final_e1": "gate_federated",
    "final_central_e1": "gate_centralized",
    "final_merlin_e1": "merlin_mesh",
    "ext_merlin_e1_seeds": "merlin_mesh",
    "final_classical_e1": "classical_mlp",
    "ext_classical_e1_seeds": "classical_mlp",
}
COST_TARGET = "0.2"


def main() -> None:
    """Write the per-seed table."""
    rows = []
    for sweep_id, system in SYSTEM_BY_SWEEP.items():
        status = json.loads((SWEEPS / sweep_id / "sweep_status.json").read_text())
        for run in status["runs"]:
            if run["status"] != "COMPLETED":
                raise RuntimeError(f"{sweep_id}: {run['run_id']} is {run['status']}")
            metrics = json.loads((SWEEPS / sweep_id / run["metrics_path"]).read_text())
            reached = metrics["steps_to_cost_target"].get(COST_TARGET)
            rows.append(
                {
                    "system": system,
                    "sweep": sweep_id,
                    "optimizer": run["candidate"]["optimizer"],
                    "lr": run["candidate"]["lr"],
                    "seed": run["seed"],
                    "test_accuracy_percent": 100.0
                    * metrics["final"]["test"]["accuracy"],
                    "train_cost_final": metrics["final"]["train"]["cost"],
                    "steps_to_cost_0.2": "" if reached is None else reached,
                }
            )
    out = PROJECT_DIR / "results" / "per_seed_e1.csv"
    with out.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} rows to {out}")


if __name__ == "__main__":
    main()
