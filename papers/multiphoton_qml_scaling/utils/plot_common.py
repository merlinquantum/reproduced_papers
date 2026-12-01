"""Shared helpers for the figure scripts: artifact loading, saving and scope labels."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

PAPER_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = PAPER_DIR / "results"
PHOTON_COLORS = {1: "#3C5488", 2: "#F39B7F", 3: "#00A087", 4: "#4DBBD5", 5: "#E64B35"}


def load_json(path: Path) -> dict:
    return json.loads(Path(path).read_text())


def save_figure(figure, name: str, artifact_dir: Path, scope: str) -> list[Path]:
    """Stamp the result-scope label and write PNG + PDF to the artifact dir and results/.

    Parameters
    ----------
    figure : matplotlib.figure.Figure
        Figure to save.
    name : str
        File stem, e.g. ``fig2_capacity``.
    artifact_dir : pathlib.Path
        Run or sweep directory the figure was made from.
    scope : str
        Result-scope label (``paper-accurate``, ``raw-data re-analysis``, ...).

    Returns
    -------
    list of pathlib.Path
        Written files.
    """
    # Below the axes (bbox_inches="tight" keeps it) so it never covers an axis label.
    figure.text(0.995, -0.04, scope, ha="right", va="top", fontsize=7, color="0.35")
    written = []
    RESULTS_DIR.mkdir(exist_ok=True)
    for directory in (Path(artifact_dir), RESULTS_DIR):
        for suffix in (".png", ".pdf"):
            path = directory / f"{name}{suffix}"
            figure.savefig(path, dpi=200, bbox_inches="tight")
            written.append(path)
    plt.close(figure)
    return written


def sweep_runs(sweep_dir: Path) -> list[dict]:
    """Completed runs of a sweep with their candidate, repetition and run directory."""
    status = load_json(Path(sweep_dir) / "sweep_status.json")
    runs = []
    for entry in status["runs"]:
        if entry["status"] != "COMPLETED":
            continue
        runs.append({**entry, "path": (Path(sweep_dir) / entry["run_dir"]).resolve()})
    return runs


def padded(curve: np.ndarray, horizon: int) -> np.ndarray:
    """First ``horizon`` values, padded with the last one (authors' ``tolerant_mean``)."""
    curve = np.asarray(curve, dtype=np.float64)
    if curve.size >= horizon:
        return curve[:horizon]
    return np.concatenate([curve, np.repeat(curve[-1], horizon - curve.size)])
