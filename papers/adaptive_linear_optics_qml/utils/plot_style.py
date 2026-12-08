"""Shared figure style for the Phase 03 plots.

Categorical colours are the dataviz reference palette's first four slots, in
fixed order, so a given series keeps its colour across figures. Each series
also gets a distinct marker or line style, so identity never relies on colour
alone.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SERIES_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
SERIES_MARKERS = ["o", "s", "^", "D"]
SURFACE = "#fcfcfb"
TEXT_PRIMARY = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
GRID = "#e4e3df"
SEQUENTIAL_CMAP = "Blues"

# Result-scope label (scientific-validity policy): the paper reports no
# numbers, so every figure is a numerical verification on synthetic Haar
# instances (validity level V4), not a paper-value comparison.
SCOPE_LABEL = "Numerical verification on seeded Haar instances (V4, synthetic)"


def apply_style() -> None:
    """Set recessive axes, a light surface and text tokens."""
    plt.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "axes.edgecolor": GRID,
            "axes.labelcolor": TEXT_PRIMARY,
            "axes.titlecolor": TEXT_PRIMARY,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "xtick.color": TEXT_SECONDARY,
            "ytick.color": TEXT_SECONDARY,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "lines.linewidth": 2.0,
            "lines.markersize": 6,
            "legend.frameon": False,
            "font.size": 10,
        }
    )


def load_metrics(run_dir: Path) -> dict:
    """Load ``metrics.json`` of a completed run (checked via ``run_status.json``)."""
    status = json.loads((run_dir / "run_status.json").read_text())
    if status["status"] != "COMPLETED":
        raise ValueError(f"{run_dir} has status {status['status']}")
    return json.loads((run_dir / status["metrics_path"]).read_text())


def save(figure, run_dirs: list[Path], results_dir: Path, name: str) -> list[Path]:
    """Save a figure as PNG to every source run directory and to ``results/``."""
    paths = []
    for directory in (*run_dirs, results_dir):
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{name}.png"
        figure.savefig(path, dpi=160, bbox_inches="tight")
        paths.append(path)
    plt.close(figure)
    return paths


def scope_footer(figure, seeds: int | str) -> None:
    """Write the result-scope label and seed count (or a seed description) under the figure."""
    figure.text(
        0.01,
        -0.02,
        f"{SCOPE_LABEL}; {seeds if isinstance(seeds, str) else f'{seeds} seeds'}.",
        color=TEXT_SECONDARY,
        fontsize=8,
        ha="left",
        va="top",
    )
