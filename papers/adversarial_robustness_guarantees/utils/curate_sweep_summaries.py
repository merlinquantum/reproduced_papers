"""Copy the reported sweeps' ``summary.json`` into ``results/sweep_summaries/``.

``outdir/`` is gitignored, so the notebook reads these curated copies instead.
Each copy is the unchanged ``summary.json`` (metrics of every run, no absolute
paths). ``manifest.json`` records, per sweep: the source directory, sweep status,
expected and completed runs, code revision, start and end times, device, dtype,
seeds and the SHA-256 of the copied file.

Usage (from the paper folder)::

    python utils/curate_sweep_summaries.py
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
SWEEPS_DIR = PROJECT_DIR / "outdir" / "sweeps"
CURATED_DIR = PROJECT_DIR / "results" / "sweep_summaries"

# The sweeps the README reports (sweep ledger), by directory name.
REPORTED_SWEEPS = {
    "green_theorem_checks": "green_theorem_checks_20261123-152927",
    "e6_spoof_failure_rate": "e6_spoof_failure_rate_20261123-153513",
    "e7_loe_hea_gpu": "e7_loe_hea_gpu_20261123-173511",
    "e8_approx_attack": "e8_approx_attack_20261123-181029",
    "e9_lr_grid": "e9_lr_grid_20261123-153813",
    "e9_adversary_gpu": "e9_adversary_gpu_20261123-213616",
    "e10_mnist_gpu": "e10_mnist_gpu_20261125-033252",
    "e10_haar_init_n6": "e10_haar_init_n6_20261126-104010",
    "e10_haar_init_gpu": "e10_haar_init_gpu_20261126-093955",
    "e10_feature_mapping_n6": "e10_feature_mapping_n6_20261126-143452",
    "e10_adversary_budget_n6": "e10_adversary_budget_n6_20261127-093901",
    "e10_flip_probability_gpu": "e10_flip_probability_gpu_20261127-090310",
    "photonic_merlin_gpu": "photonic_merlin_gpu_20261127-150710",
    "e14_matched_attack_gpu": "e14_matched_attack_gpu_20261130-104849",
}


def _run_settings(sweep_dir: Path, status: dict) -> dict:
    devices, dtypes, seeds = set(), set(), set()
    for run in status["runs"]:
        if run["status"] != "COMPLETED":
            continue
        snapshot = json.loads((sweep_dir / run["config_path"]).read_text())
        devices.add(str(snapshot["device"]))
        dtypes.add(str(snapshot["dtype"]))
        seeds.add(int(snapshot["seed"]))
    return {
        "devices": sorted(devices),
        "dtypes": sorted(dtypes),
        "run_seeds": sorted(seeds),
    }


def main() -> None:
    CURATED_DIR.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for sweep_id, directory in REPORTED_SWEEPS.items():
        sweep_dir = SWEEPS_DIR / directory
        status = json.loads((sweep_dir / "sweep_status.json").read_text())
        target = CURATED_DIR / f"{sweep_id}.json"
        shutil.copyfile(sweep_dir / "summary.json", target)
        completed = sum(run["status"] == "COMPLETED" for run in status["runs"])
        manifest[sweep_id] = {
            "source": f"outdir/sweeps/{directory}",
            "sweep_status": status["status"],
            "expected_runs": status["expected_runs"],
            "completed_runs": completed,
            "code": status["code"],
            "started_at": status.get("started_at"),
            "completed_at": status.get("completed_at"),
            **_run_settings(sweep_dir, status),
            "summary_sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
        }
    (CURATED_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    for sweep_id, entry in manifest.items():
        print(
            f"{sweep_id}: {entry['sweep_status']} "
            f"{entry['completed_runs']}/{entry['expected_runs']} {entry['devices']}"
        )


if __name__ == "__main__":
    main()
