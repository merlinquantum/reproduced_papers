"""Shared matplotlib style for the S2 figures (reference categorical palette, recessive axes)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SERIES_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600"]
TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#666666"
GRID_COLOR = "#e6e6e6"


def apply_style() -> None:
    """Set rcParams for thin marks, light grid and neutral text."""
    plt.rcParams.update(
        {
            "figure.facecolor": "#ffffff",
            "axes.facecolor": "#ffffff",
            "axes.edgecolor": TEXT_SECONDARY,
            "axes.labelcolor": TEXT_PRIMARY,
            "axes.grid": True,
            "grid.color": GRID_COLOR,
            "grid.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.color": TEXT_SECONDARY,
            "ytick.color": TEXT_SECONDARY,
            "lines.linewidth": 2.0,
            "font.size": 10,
        }
    )


def add_scope_label(figure, label: str) -> None:
    """Print the result-scope label under the figure."""
    figure.text(
        0.01, 0.005, label, fontsize=8, color=TEXT_SECONDARY, ha="left", va="bottom"
    )


def save_figure(figure, name: str, directories: list[Path]) -> list[Path]:
    """Save ``name`` (PNG, 200 dpi) into every directory and return the written paths."""
    written = []
    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / name
        figure.savefig(path, dpi=200, bbox_inches="tight")
        written.append(path)
    plt.close(figure)
    return written
