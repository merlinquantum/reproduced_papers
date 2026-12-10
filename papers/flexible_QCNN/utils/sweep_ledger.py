"""Check a sweep's coverage and print its execution ledger as Markdown.

Usage (from the paper folder)::

    python utils/sweep_ledger.py outdir/run_YYYYMMDD-HHMMSS

The planned candidate set is re-expanded from the sweep's own
``config_snapshot.json`` with ``lib.runner.expand_candidates`` and compared
with the runs recorded in ``sweep_status.json``. Every run's status, metrics
file and finite accuracies are checked. Exits with status 1 unless the sweep
is complete (observed set == planned set, every run COMPLETED with readable,
finite metrics).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

PAPER_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = PAPER_DIR.parents[1]
for import_root in (REPO_ROOT, PAPER_DIR):
    sys.path.insert(0, str(import_root))

from lib.runner import candidate_run_id, expand_candidates  # noqa: E402


def _finite_metrics(metrics: dict) -> bool:
    for record in metrics.get("records", []):
        for key in ("accuracy", "test_accuracy", "test_loss"):
            value = record.get(key)
            if value is not None and not math.isfinite(value):
                return False
    return True


def check_sweep(sweep_dir: Path) -> tuple[list[str], list[str]]:
    """Return the Markdown ledger lines and a list of coverage problems.

    Parameters
    ----------
    sweep_dir : pathlib.Path
        Sweep directory holding ``sweep_status.json`` and ``config_snapshot.json``.

    Returns
    -------
    tuple of list of str
        Ledger table lines, then problems (empty for a complete sweep).
    """
    status = json.loads((sweep_dir / "sweep_status.json").read_text())
    snapshot = json.loads((sweep_dir / "config_snapshot.json").read_text())
    planned = {candidate_run_id(c) for c in expand_candidates(snapshot)}
    runs = status["runs"]
    observed = [run["run_id"] for run in runs]
    problems = []
    if len(observed) != len(set(observed)):
        problems.append("duplicate run IDs in sweep_status.json")
    if len(planned) != status["expected_runs"]:
        problems.append(
            f"expected_runs {status['expected_runs']} != {len(planned)} planned candidates"
        )
    for missing in sorted(planned - set(observed)):
        problems.append(f"missing planned run {missing}")
    for extra in sorted(set(observed) - planned):
        problems.append(f"unplanned run {extra}")

    lines = [
        "| Candidate | Seed | Attempt | Status | Run log | Run status | Config snapshot | Metric artifact | Code commit | Notes |",
        "|---|---|---:|---|---|---|---|---|---|---|",
    ]
    for run in runs:
        run_dir = sweep_dir / run["run_dir"]
        run_status = json.loads((run_dir / "run_status.json").read_text())
        metrics_path = sweep_dir / run["metrics_path"]
        note = ""
        if run_status["status"] != "COMPLETED" or run["status"] != "COMPLETED":
            problems.append(f"{run['run_id']} is {run_status['status']}")
            note = "not completed"
        elif not metrics_path.is_file():
            problems.append(f"{run['run_id']} has no metrics")
            note = "metrics missing"
        elif not _finite_metrics(json.loads(metrics_path.read_text())):
            problems.append(f"{run['run_id']} has non-finite metrics")
            note = "non-finite metrics"
        code = run_status["code"]
        commit = f"{code['commit'][:7]}{' (dirty)' if code['dirty'] else ''}"
        candidate = {k: v for k, v in run["candidate"].items() if k != "seed"}
        lines.append(
            f"| `{json.dumps(candidate)}` | {run['seed']} | 1 | {run_status['status']} | "
            f"`{run['run_log']}` | `{run['run_status']}` | `{run['config_path']}` | "
            f"`{run['metrics_path']}` | `{commit}` | {note} |"
        )
    if status["status"] != "COMPLETED":
        problems.append(f"sweep status is {status['status']}")
    return lines, problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("sweep_dir", type=Path)
    args = parser.parse_args(argv)
    lines, problems = check_sweep(args.sweep_dir)
    print("\n".join(lines))
    print()
    if problems:
        print("PARTIAL SWEEP")
        for problem in problems:
            print(f"- {problem}")
        return 1
    print(f"COMPLETE SWEEP: {len(lines) - 2} planned runs observed and completed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
