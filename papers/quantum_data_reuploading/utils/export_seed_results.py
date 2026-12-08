"""Export the per-run results of every sweep into one durable JSON file.

The raw sweep directories live under the git-ignored ``outdir/``. The notebook needs the
individual seed results to show uncertainty, so this script reads each sweep's
``sweep_status.json`` and per-run ``metrics.json`` and writes ``results/seed_results.json``
(one record per training run, with the provenance of its sweep), a copy of the
evaluation-only theory-check metrics, and ``results/sweep_completeness.json`` (planned
versus completed runs and the completeness classification of every sweep, copied from
each sweep's ``summary.json``). Nothing is recomputed: values are copied.

Usage
-----
``python utils/export_seed_results.py --outdir outdir``
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
CLASSIFICATION_KEYS = ("final_epoch", "best_validation", "best_test_reference")


def _run_record(sweep_dir: Path, run: dict) -> dict:
    metrics = json.loads((sweep_dir / run["metrics_path"]).read_text(encoding="utf-8"))
    status = json.loads((sweep_dir / run["run_status"]).read_text(encoding="utf-8"))
    record = {
        "label": run["label"],
        "seed": run["seed"],
        "layers": metrics["model"]["layers"],
        "model": metrics["model"]["name"],
        "task": metrics["task"],
        "kind": metrics["kind"],
        "parameter_count": metrics["model"]["parameter_count"],
        "epochs": metrics["training"]["epochs"],
        # Runs made before the `training.loss` option existed (Phase 3 sweeps) did not
        # record it; they all trained with MSE.
        "loss_function": metrics["training"].get("loss", "mse"),
        "wall_seconds": metrics["training"]["wall_seconds"],
        "run_status": status["status"],
        "code_commit": status["code"]["commit"],
        "code_dirty": status["code"]["dirty"],
    }
    if metrics["kind"] == "classification":
        for rule in CLASSIFICATION_KEYS:
            record[rule] = metrics["selection_rules"][rule]
        record["final_loss"] = metrics["curves"]["loss"][-1]
        record["final_train_accuracy"] = metrics["curves"]["train_accuracy"][-1]
        record["output_threshold"] = metrics["output_threshold"]
        if "photonic" in metrics:
            record["test_success_probability"] = metrics["photonic"][
                "test_success_probability"
            ]["mean"]
    else:
        for key in (
            "final_mse",
            "best_mse",
            "polynomial_least_squares_mse",
            "target_variance",
            "final_unexplained_variance_fraction",
            "target",
        ):
            if key in metrics:
                record[key] = metrics[key]
    return record


def main(argv: list[str] | None = None) -> int:
    """Write ``results/seed_results.json`` and ``results/theory_checks_metrics.json``.

    Parameters
    ----------
    argv : list of str | None
        Command-line arguments. Default value is None, which reads ``sys.argv``.

    Returns
    -------
    int
        Zero on success.
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--outdir", type=Path, required=True)
    args = parser.parse_args(argv)

    sweeps = {}
    for sweep_dir in sorted(args.outdir.glob("sweep_*")):
        plan = json.loads((sweep_dir / "sweep_plan.json").read_text(encoding="utf-8"))
        status = json.loads(
            (sweep_dir / "sweep_status.json").read_text(encoding="utf-8")
        )
        summary = json.loads((sweep_dir / "summary.json").read_text(encoding="utf-8"))
        sweeps[plan["name"]] = {
            "directory": sweep_dir.name,
            "description": plan["description"],
            "coverage": summary["coverage"],
            "expected_runs": summary["expected_runs"],
            "successful_runs": summary["successful_runs"],
            "runs": [
                _run_record(sweep_dir, run)
                for run in status["runs"]
                if run["status"] == "COMPLETED"
            ],
        }
    results = PROJECT_DIR / "results"
    results.mkdir(exist_ok=True)
    (results / "seed_results.json").write_text(
        json.dumps({"sweeps": sweeps}, indent=1), encoding="utf-8"
    )
    theory_run = sorted((args.outdir / "theory_checks_swap").glob("run_*"))[-1]
    (results / "theory_checks_metrics.json").write_text(
        (theory_run / "metrics.json").read_text(encoding="utf-8"), encoding="utf-8"
    )
    completeness = {
        name: {
            "directory": sweep["directory"],
            "expected_runs": sweep["expected_runs"],
            "successful_runs": sweep["successful_runs"],
            "complete_sweep": sweep["successful_runs"] == sweep["expected_runs"]
            and len(sweep["runs"]) == sweep["expected_runs"],
            "coverage": sweep["coverage"],
        }
        for name, sweep in sweeps.items()
    }
    (results / "sweep_completeness.json").write_text(
        json.dumps(
            {
                "sweeps": completeness,
                "total_expected_runs": sum(
                    c["expected_runs"] for c in completeness.values()
                ),
                "total_successful_runs": sum(
                    c["successful_runs"] for c in completeness.values()
                ),
                "all_sweeps_complete": all(
                    c["complete_sweep"] for c in completeness.values()
                ),
            },
            indent=1,
        ),
        encoding="utf-8",
    )
    total = sum(len(sweep["runs"]) for sweep in sweeps.values())
    print(
        f"exported {total} runs from {len(sweeps)} sweeps; theory run {theory_run.name}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
