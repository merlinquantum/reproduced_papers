"""Shared paths and checkpoint references for the 2026-12-09 review diagnostics.

The ``review_*.py`` utilities read stored sweep checkpoints under
``outdir/sweeps/`` (not committed; see ``results/review/INDEX.md``) and write
JSON to ``results/review/``. None of them trains a forecaster.
"""

from __future__ import annotations

import glob
import hashlib
import json
import sys
from pathlib import Path

PAPER_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = PAPER_DIR.parents[1]
for _path in (REPO_ROOT, PAPER_DIR, PAPER_DIR / "utils"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

SWEEPS_DIR = PAPER_DIR / "outdir" / "sweeps"
REVIEW_OUT = PAPER_DIR / "results" / "review"

# Seed directories of the checkpoints the review uses (one run_* inside each).
CHECKPOINTS = {
    "S1_A0_seed0": "e1_main_20261105-121437/A0_none/seed0",
    "S1_A1_seed0": "e1_main_20261105-121437/A1_qcbm/seed0",
    "S1_A2_seed0": "e1_main_20261105-121437/A2_empirical/seed0",
    "S3_A3_seed0": "e1_fair_gmm_20261112-130101/A3_gmm/seed0",
    "A1P_seed0": "e1_merlin_20261110-155442/A1P_photonic/seed0",
    "D1_A0_e100": "e1_gap_diag_20261109-103509/D1_A0_e100/seed0",
    "U1_A0_long": "e1_check_stability_20261208-161202/U1_A0_long/seed0",
    "U2_A0_unitary": "e1_check_stability_20261208-161202/U2_A0_unitary/seed0",
    "U3_A0_long_unitary": "e1_check_stability_20261208-161202/U3_A0_long_unitary/seed0",
}


def run_dir(name: str) -> Path:
    """Resolve the single ``run_*`` directory of a named checkpoint.

    Raises
    ------
    FileNotFoundError
        If the seed directory does not hold exactly one run.
    """
    matches = sorted(glob.glob(str(SWEEPS_DIR / CHECKPOINTS[name] / "run_*")))
    if len(matches) != 1:
        raise FileNotFoundError(
            f"{name}: expected one run in {SWEEPS_DIR / CHECKPOINTS[name]}, found {len(matches)}"
        )
    return Path(matches[0])


def load_run_config(name: str) -> dict:
    """Return the run's ``config_snapshot.json`` for CPU use on this machine.

    Historical snapshots store the absolute ``data_root`` and ``outdir`` of the
    machine that ran them. ``data_root`` is cleared so the shared runtime
    resolves it (``DATA_DIR`` or ``<repo>/data``); ``dataset.file`` is relative
    and is kept.
    """
    cfg = json.loads((run_dir(name) / "config_snapshot.json").read_text())
    cfg["device"] = "cpu"
    cfg["data_root"] = None
    return cfg


def sha256(path: Path) -> str:
    """Full-file SHA-256."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def checkpoint_reference(name: str) -> dict:
    """Relative path and hashes of a run's model and prior files."""
    directory = run_dir(name)
    reference = {"run_dir": str(directory.relative_to(PAPER_DIR))}
    for filename in ("model_state.pt", "prior.npy"):
        if (directory / filename).exists():
            reference[f"{filename}_sha256"] = sha256(directory / filename)
    return reference


def write_json(payload: dict, out: Path) -> None:
    """Write ``payload`` as indented JSON, creating the parent directory."""
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=1))
    print(
        f"wrote {out.relative_to(PAPER_DIR) if out.is_relative_to(PAPER_DIR) else out}"
    )
