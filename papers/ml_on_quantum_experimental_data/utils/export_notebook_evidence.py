"""Export the per-seed evidence the notebook needs into one committed JSON file.

``outdir/`` is git-ignored, so the notebook cannot read run directories on a fresh
clone. This script copies the aggregate blocks (which keep every per-seed /
per-instance value) and the run provenance of the evidence runs into
``results/notebook_evidence.json``.

Usage (from the paper folder)::

    .venv/bin/python utils/export_notebook_evidence.py \
        --run e1=outdir/<run> --run e2=outdir/<run> ... --run timing=outdir/<run>
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

REQUIRED_KEYS = (
    "e1",
    "e2",
    "e3",
    "e6",
    "e6_equal_noise",
    "e7",
    "e8",
    "e10",
    "e10_cx_first",
    "merlin_e1",
    "merlin_e1_shot_noise",
    "merlin_e2",
    "timing",
)


def _provenance(run_dir: Path) -> dict:
    """Run identity, code state, seeds and wall-clock from ``run_status.json``."""
    status = json.loads((run_dir / "run_status.json").read_text())
    if status["status"] != "COMPLETED":
        raise RuntimeError(f"{run_dir} is {status['status']}, not COMPLETED")
    snapshot = json.loads((run_dir / "config_snapshot.json").read_text())

    def _parse(stamp: str) -> datetime:
        return datetime.fromisoformat(stamp.replace("Z", "+00:00"))

    return {
        "run_dir": run_dir.name,
        "run_id": status["run_id"],
        "variant": snapshot["variant"],
        "experiment": snapshot["experiment"],
        "seeds": snapshot["seeds"],
        "code": status["code"],
        "config_sha256": status["config_sha256"],
        "metrics_sha256": status["metrics_sha256"],
        "started_at": status["started_at"],
        "completed_at": status["completed_at"],
        "wall_clock_seconds": (
            _parse(status["completed_at"]) - _parse(status["started_at"])
        ).total_seconds(),
    }


def _ssh_per_seed(metrics: dict) -> list[dict]:
    """SSH transfer predictions and errors for every seed (E2 keeps them per seed)."""
    return [
        {
            "seed": seed["seed"],
            "inter": seed["ssh_transfer"]["inter"],
            "edge_exact": seed["ssh_transfer"]["edge_exact"],
            "mitigated": seed["ssh_transfer"]["mitigated"],
        }
        for seed in metrics["per_seed"]
    ]


def _lambda_per_seed(metrics: dict) -> list[dict]:
    return [
        {"seed": seed["seed"], "lambda_sweep": seed["lambda_sweep"]}
        for seed in metrics["per_seed"]
    ]


def export(runs: dict[str, Path]) -> dict:
    """Build the evidence document.

    Parameters
    ----------
    runs : dict[str, pathlib.Path]
        Evidence key → run directory; must contain every key in ``REQUIRED_KEYS``.

    Returns
    -------
    dict
        JSON-serializable evidence with provenance, aggregates and per-seed data.

    Raises
    ------
    KeyError
        If a required run key is missing.
    """
    missing = [key for key in REQUIRED_KEYS if key not in runs]
    if missing:
        raise KeyError(f"missing runs: {missing}")
    evidence = {"evidence_level": "substitute-data (V4)", "runs": {}}
    for key, run_dir in runs.items():
        metrics = json.loads((run_dir / "metrics.json").read_text())
        entry = {"provenance": _provenance(run_dir)}
        if key == "timing":
            entry["metrics"] = metrics
        else:
            entry.update(
                {k: v for k, v in metrics.items() if k.startswith("aggregate")}
            )
        if key in ("e2", "merlin_e2"):
            entry["ssh_per_seed"] = _ssh_per_seed(metrics)
        if key == "e3":
            entry["lambda_per_seed"] = _lambda_per_seed(metrics)
        evidence["runs"][key] = entry
    return evidence


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", action="append", required=True, metavar="KEY=RUN_DIR")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "results/notebook_evidence.json",
    )
    args = parser.parse_args()
    runs = {}
    for item in args.run:
        key, path = item.split("=", 1)
        runs[key] = Path(path)
    evidence = export(runs)
    args.output.write_text(json.dumps(evidence, indent=1))
    print(f"wrote {args.output} ({args.output.stat().st_size / 1024:.0f} KiB)")


if __name__ == "__main__":
    main()
