"""Shared look of the reproduction's figures: palette, ink, marks and saving.

Colours follow a fixed categorical order, checked for colour-vision-deficiency
separation of neighbouring series on the light surface. Figures follow the
paper's axes: the paper's values and this reproduction's runs sit in separate rows.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SERIES = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100")  # blue, orange, aqua, yellow
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
BASELINE = "#c3c2b7"


def apply_style() -> None:
    """Set the matplotlib defaults shared by every figure."""
    plt.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "font.family": "sans-serif",
            "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
            "font.size": 9,
            "text.color": INK,
            "axes.titlesize": 10,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.titlecolor": INK,
            "axes.labelcolor": INK_SECONDARY,
            "axes.edgecolor": BASELINE,
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.grid.axis": "y",
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "grid.linestyle": "-",
            "xtick.color": BASELINE,
            "ytick.color": BASELINE,
            "xtick.labelcolor": INK_SECONDARY,
            "ytick.labelcolor": INK_SECONDARY,
            "legend.frameon": False,
            "legend.fontsize": 8,
            "legend.labelcolor": INK_SECONDARY,
            "lines.linewidth": 2,
        }
    )


def grouped_bars(ax, groups, means, labels) -> None:
    """Draw grouped bars as in the paper's figures, one series per label.

    ``means[i][g]`` is the bar height of series ``i`` in group ``g``.
    """
    width = 0.8 / len(labels)
    for i, (label, colour) in enumerate(zip(labels, SERIES, strict=False)):
        positions = [g - 0.4 + width * (i + 0.5) for g in range(len(groups))]
        ax.bar(positions, means[i], width * 0.92, color=colour, label=label, zorder=2)
    ax.set_xticks(range(len(groups)), groups)


def scope_note(fig, text: str) -> None:
    """Write the result-scope label under the panels."""
    fig.text(
        0.01, 0.005, text, ha="left", va="bottom", fontsize=7.5, color=MUTED, wrap=True
    )


def save(fig, name: str, *folders: Path) -> list[Path]:
    """Save ``<name>.png`` in every folder (the sweep folder and ``results/``)."""
    paths = []
    for folder in folders:
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{name}.png"
        fig.savefig(path, dpi=200, bbox_inches="tight")
        paths.append(path)
    plt.close(fig)
    return paths
