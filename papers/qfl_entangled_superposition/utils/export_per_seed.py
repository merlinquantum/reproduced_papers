"""Export per-seed results of the evidence sweeps into compact files under results/.

The raw run directories in ``outdir/`` are git-ignored, so the notebook reads
these curated copies instead. Values come from each completed run's
``metrics.json`` (never from log text), located through the sweep ledger
``sweep_status.json``.

Written files
-------------
``results/per_seed_final_metrics.csv``
    One row per completed evidence run: sweep, candidate, seed, final-round test
    and validation accuracy per depth, test fidelity to the full-depth state,
    test entanglement entropy and test KL to the full depth (empty for the
    classical control, which has no quantum state), and wall-clock seconds.
``results/per_round_test_accuracy_s2b.csv``
    Per-round test accuracy per depth for the S2b (lr 0.2) candidates at
    17 dB and on the ideal channel, used for the learning-curve figure.

Usage (from the paper directory)::

    python utils/export_per_seed.py
"""

from __future__ import annotations

import csv
import json
import re
from datetime import datetime
from pathlib import Path

PAPER_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = PAPER_DIR / "results"
SWEEP_SUMMARY_DIR = RESULTS_DIR / "sweeps"
OUTDIR = PAPER_DIR / "outdir"
NUM_DEPTHS = 3
LEARNING_CURVE_SWEEP = "main_comparison_lr0.2"
LEARNING_CURVE_CANDIDATE = re.compile(
    r"^(esqfl_snr17|vanilla_qfl_snr17|vanilla_sqnn_snr17|esqfl_ideal_channel)_a(0\.1|1|10)$"
)


def evidence_sweep_ids() -> list[str]:
    """Return the sweep ids that have a curated summary in results/sweeps/."""
    ids = []
    for path in sorted(SWEEP_SUMMARY_DIR.glob("sweep_*.json")):
        if path.stem.endswith("_plan"):
            continue
        ids.append(path.stem.removeprefix("sweep_"))
    return ids


def sweep_directory(sweep_id: str) -> Path:
    """Return the unique outdir directory of a sweep id.

    Raises
    ------
    FileNotFoundError
        If no directory or more than one directory matches the id exactly.
    """
    pattern = re.compile(rf"^sweep_{re.escape(sweep_id)}_\d{{8}}-\d{{6}}$")
    matches = [p for p in OUTDIR.iterdir() if p.is_dir() and pattern.match(p.name)]
    if len(matches) != 1:
        raise FileNotFoundError(
            f"Expected one outdir directory for sweep '{sweep_id}', found {matches}"
        )
    return matches[0]


def _seconds_between(start: str, end: str) -> float:
    fmt = "%Y-%m-%dT%H:%M:%SZ"
    return (datetime.strptime(end, fmt) - datetime.strptime(start, fmt)).total_seconds()


def _depth_values(block: dict, key: str) -> list:
    values = block.get(key)
    if values is None:
        return [""] * NUM_DEPTHS
    # The power-allocation sweep includes L = 2 runs; their L3 columns stay empty.
    if not 1 <= len(values) <= NUM_DEPTHS:
        raise ValueError(f"Expected 1..{NUM_DEPTHS} depths for '{key}', got {values}")
    return list(values) + [""] * (NUM_DEPTHS - len(values))


def export() -> tuple[int, int]:
    """Write both CSV files and return (final-metric rows, learning-curve rows)."""
    final_rows, curve_rows = [], []
    for sweep_id in evidence_sweep_ids():
        sweep_dir = sweep_directory(sweep_id)
        ledger = json.loads((sweep_dir / "sweep_status.json").read_text())
        for run in ledger["runs"]:
            if run["status"] != "COMPLETED":
                raise ValueError(
                    f"{sweep_id}/{run['run_id']} is {run['status']}; curated sweeps are complete"
                )
            run_dir = sweep_dir / run["run_dir"]
            metrics = json.loads((run_dir / "metrics.json").read_text())
            status = json.loads((run_dir / "run_status.json").read_text())
            test, validation = metrics["final_test"], metrics["final_validation"]
            row = {
                "sweep": sweep_id,
                "candidate": run["candidate"]["name"],
                "seed": run["seed"],
                "wall_clock_s": _seconds_between(
                    status["started_at"], status["completed_at"]
                ),
            }
            for name, block, key in (
                ("test_acc", test, "accuracy"),
                ("val_acc", validation, "accuracy"),
                ("test_fidelity", test, "fidelity_to_full"),
                ("test_entropy", test, "entanglement_entropy"),
                ("test_kl", test, "kl_to_full"),
            ):
                for depth, value in enumerate(_depth_values(block, key), start=1):
                    row[f"{name}_L{depth}"] = value
            final_rows.append(row)
            if sweep_id == LEARNING_CURVE_SWEEP and LEARNING_CURVE_CANDIDATE.match(
                row["candidate"]
            ):
                for round_index, evaluation in enumerate(metrics["history"]["test"]):
                    curve_rows.append(
                        {
                            "candidate": row["candidate"],
                            "seed": row["seed"],
                            "round": round_index + 1,
                            **{
                                f"test_acc_L{d + 1}": round(
                                    evaluation["accuracy"][d], 5
                                )
                                for d in range(NUM_DEPTHS)
                            },
                        }
                    )
    for path, rows in (
        (RESULTS_DIR / "per_seed_final_metrics.csv", final_rows),
        (RESULTS_DIR / "per_round_test_accuracy_s2b.csv", curve_rows),
    ):
        with path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    return len(final_rows), len(curve_rows)


if __name__ == "__main__":
    final_count, curve_count = export()
    print(f"per_seed_final_metrics.csv: {final_count} runs")
    print(f"per_round_test_accuracy_s2b.csv: {curve_count} rows")
