"""Shared figure style and saving for the plot_*.py scripts."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PAPER_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = PAPER_DIR / "results"
sys.path.insert(0, str(PAPER_DIR))
sys.path.insert(0, str(PAPER_DIR.parents[1]))  # repository root, for runtime_lib

SCOPE_LABEL = (
    "substitute-data (GoiEner, not the paper's E.ON set); simulator only; "
    "absolute values not comparable with the paper"
)

# Validated categorical order (fixed; colour follows the model, never its rank).
MODEL_COLORS = {
    "kqrc_rm": "#257de0",
    "kqrc_rm_per_series": "#6a4ce2",
    "esn_krr": "#f47230",
    "esn_krr_joint": "#00b894",
    "rbf_krr_lag": "#f2a600",
    "ridge_lag": "#ee7fac",
    "persistence": "#666666",
    "qgp": "#257de0",
    "qgp_all_pairs": "#6a4ce2",
    "pkqrc_merlin": "#008a17",
    "pqgp_merlin": "#008a17",
    "sbr_krr": "#6a4ce2",
    "moving_average": "#ec4647",
    "gp_lmc": "#f47230",
    "gp_rbf": "#00b894",
    "gp_matern52": "#f2a600",
    "gp_rq": "#ee7fac",
}
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
INK, INK_2 = "#191919", "#666666"

plt.rcParams.update(
    {
        "axes.edgecolor": INK_2,
        "axes.labelcolor": INK,
        "xtick.color": INK_2,
        "ytick.color": INK_2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": "#e6e6e6",
        "grid.linewidth": 0.6,
        "axes.axisbelow": True,
        "font.size": 9,
        "legend.frameon": False,
        "lines.linewidth": 2,
    }
)


def color(model: str) -> str:
    """Fixed colour of a model name."""
    return MODEL_COLORS[model]


def finish(
    fig, title: str, run_dir: Path, name: str, extra_label: str = ""
) -> list[Path]:
    """Add the title and scope label, save PNG to the run directory and results/."""
    fig.suptitle(title, color=INK, fontsize=11, x=0.01, ha="left")
    label = f"{extra_label}; {SCOPE_LABEL}" if extra_label else SCOPE_LABEL
    fig.text(0.01, 0.005, label, color=INK_2, fontsize=7.5, ha="left", va="bottom")
    paths = []
    for folder in (Path(run_dir), RESULTS_DIR):
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{name}.png"
        fig.savefig(path, dpi=150, bbox_inches="tight")
        paths.append(path)
    plt.close(fig)
    return paths
