"""Shared helpers for the Phase 3 summary and plotting utilities.

Every utility takes run directories on the command line, reads their structured
artifacts (``metrics.json`` and ``records.json``), and never hard-codes a run path.
"""

from __future__ import annotations

import json
from pathlib import Path

PAPER_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PAPER_ROOT / "results"

# Result-scope labels (scientific-validity policy). The paper is pure theory, so every
# experiment uses the synthetic data its theorems define.
SCOPE_LABELS = {
    "e11_vqc_vs_mnls": "synthetic-data; partial RED-tier run (extension, reduced grid, lr not tuned)",
    "e8_discrete_log": "synthetic-data; paper setting; deterministic (exact identities)",
    "p5_photonic_random_norms": "photonic adaptation (MerLin, simulated, lossless PNR); no data; multi-draw",
    "p11_photonic_vs_mnls": "photonic adaptation (MerLin, simulated, lossless PNR); synthetic-data; reduced-scope validation, lr not tuned",
}
DEFAULT_SCOPE = "synthetic-data; paper setting; multi-seed"


def scope_label(experiment: str) -> str:
    """Return the result-scope label for an experiment name.

    Parameters
    ----------
    experiment : str
        Experiment name as stored in ``metrics.json``.

    Returns
    -------
    str
        Label to print on figures and tables.
    """
    return SCOPE_LABELS.get(experiment, DEFAULT_SCOPE)


def load_run(run_dir: str | Path) -> tuple[Path, dict, list]:
    """Load a completed run's metrics and records.

    Parameters
    ----------
    run_dir : str or Path
        Run directory written by the shared runtime.

    Returns
    -------
    tuple of (Path, dict, list)
        The resolved run directory, ``metrics.json`` and ``records.json``.

    Raises
    ------
    RuntimeError
        If the run did not reach ``COMPLETED``.
    """
    run_path = Path(run_dir).resolve()
    status = json.loads((run_path / "run_status.json").read_text(encoding="utf-8"))
    if status.get("status") != "COMPLETED":
        raise RuntimeError(
            f"{run_path} has status {status.get('status')!r}, not COMPLETED"
        )
    metrics = json.loads((run_path / "metrics.json").read_text(encoding="utf-8"))
    records = json.loads((run_path / "records.json").read_text(encoding="utf-8"))
    return run_path, metrics, records


def save_figure(fig, run_path: Path, name: str) -> list[Path]:
    """Save a figure to the run directory and to ``results/``.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Figure to save.
    run_path : Path
        Run directory the figure was computed from.
    name : str
        File stem, for example ``"e2_rf_convergence"``.

    Returns
    -------
    list of Path
        The written PNG paths.
    """
    RESULTS_DIR.mkdir(exist_ok=True)
    written = []
    for target_dir in (run_path, RESULTS_DIR):
        target = target_dir / f"{name}.png"
        fig.savefig(target, dpi=150, bbox_inches="tight")
        written.append(target)
    return written


def add_scope_footer(fig, experiment: str, run_path: Path) -> None:
    """Stamp the scope label and source run on a figure.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Figure to annotate.
    experiment : str
        Experiment name, used to pick the scope label.
    run_path : Path
        Source run directory; only its name is printed.
    """
    fig.text(
        0.01,
        -0.02,
        f"{scope_label(experiment)}; source: outdir/{run_path.name}",
        fontsize=7,
        color="0.35",
        ha="left",
        va="top",
    )


# Validated categorical palette (dataviz reference instance, light mode), fixed slot order.
SERIES_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
TEXT_SECONDARY = "#5c5c5c"
REFERENCE_GRAY = "#8a8a8a"


def apply_style():
    """Apply the shared recessive-axes matplotlib style and return ``pyplot``.

    Returns
    -------
    module
        ``matplotlib.pyplot`` with the Agg backend selected.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#b0b0b0",
            "axes.labelcolor": "#2a2a2a",
            "axes.grid": True,
            "grid.color": "#e6e6e6",
            "grid.linewidth": 0.6,
            "xtick.color": TEXT_SECONDARY,
            "ytick.color": TEXT_SECONDARY,
            "lines.linewidth": 2.0,
            "lines.markersize": 5,
            "legend.frameon": False,
            "font.size": 9,
        }
    )
    return plt
