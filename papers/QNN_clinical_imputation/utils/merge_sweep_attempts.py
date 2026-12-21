"""Combine the completed seeds of several attempts of one planned sweep.

A planned sweep (one config, a fixed seed list) can be spread over several
sweep directories when failed seeds were relaunched. This script reads every
``sweep_status.json``, checks that all attempts ran the same config on the
same code state, takes each seed's single ``COMPLETED`` run, compares the
observed seeds with the planned ones and writes ``<output>.json`` with the
coverage report and the per-method statistics of ``utils/aggregate.py``.

The sweep is ``COMPLETE`` only when every planned seed has exactly one
completed run; otherwise it is ``PARTIAL`` and the missing seeds are listed.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PAPER_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = PAPER_DIR.parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(PAPER_DIR))

from utils.aggregate import summarize_runs  # noqa: E402
from utils.run_seeds import parse_seeds  # noqa: E402


def merge_attempts(sweep_dirs: list[Path], planned_seeds: list[int]) -> dict:
    """Merge the attempts of one planned sweep.

    Parameters
    ----------
    sweep_dirs : list[pathlib.Path]
        Sweep directories written by ``utils/run_seeds.py``, in attempt order.
    planned_seeds : list[int]
        Seeds of the sweep plan.

    Returns
    -------
    dict
        Coverage report (``status``, ``missing_seeds``, per-seed source run,
        failed attempts) and, under ``summary``, the per-method statistics
        over the completed seeds in increasing seed order.

    Raises
    ------
    ValueError
        If attempts differ in config or code state, a seed completed more
        than once, or a completed seed is not in the plan.
    """
    config = None
    code = None
    completed: dict[int, Path] = {}
    sources: dict[int, str] = {}
    failed_attempts: list[dict] = []
    for sweep_dir in sweep_dirs:
        status = json.loads(
            (sweep_dir / "sweep_status.json").read_text(encoding="utf-8")
        )
        attempt_code = {key: status["code"][key] for key in ("commit", "dirty")}
        if config is None:
            config, code = status["config"], attempt_code
        elif status["config"] != config or attempt_code != code:
            raise ValueError(
                f"{sweep_dir} ran {status['config']} on {attempt_code}, "
                f"expected {config} on {code}"
            )
        for run in status["runs"]:
            seed = run["seed"]
            if run["status"] != "COMPLETED":
                failed_attempts.append(
                    {
                        "seed": seed,
                        "sweep": sweep_dir.name,
                        "status": run["status"],
                    }
                )
                continue
            if seed not in planned_seeds:
                raise ValueError(f"seed {seed} of {sweep_dir} is not in the plan")
            if seed in completed:
                raise ValueError(f"seed {seed} completed in more than one attempt")
            completed[seed] = sweep_dir / run["run_dir"]
            sources[seed] = f"{sweep_dir.name}/{run['run_dir']}"
    observed = sorted(completed)
    missing = [seed for seed in planned_seeds if seed not in completed]
    return {
        "config": config,
        "code": code,
        "planned_seeds": planned_seeds,
        "observed_seeds": observed,
        "missing_seeds": missing,
        "status": "COMPLETE" if not missing else "PARTIAL",
        "run_of_seed": {str(seed): sources[seed] for seed in observed},
        "failed_attempts": failed_attempts,
        "summary": summarize_runs([completed[seed] for seed in observed]),
    }


def main() -> int:
    """Command-line entry point; exit code 1 for a partial sweep."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sweep_dirs", nargs="+", type=Path)
    parser.add_argument("--planned-seeds", required=True, help="e.g. 0-9")
    parser.add_argument("--output", required=True, type=Path, help="JSON file to write")
    args = parser.parse_args()
    merged = merge_attempts(args.sweep_dirs, parse_seeds(args.planned_seeds))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(merged, indent=2) + "\n", encoding="utf-8")
    print(
        f"{merged['status']} SWEEP | config={merged['config']} | "
        f"observed={len(merged['observed_seeds'])}/{len(merged['planned_seeds'])} | "
        f"missing={merged['missing_seeds']}"
    )
    return 0 if merged["status"] == "COMPLETE" else 1


if __name__ == "__main__":
    raise SystemExit(main())
