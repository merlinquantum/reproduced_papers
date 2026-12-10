"""Write a figure and its data table to several destinations (run dir and ``results/``).

Every curated figure carries a result-scope label (``paper-accurate``,
``preliminary``, ``partial``, ...) in its title, following the repository's
result-scope labelling convention.
"""

from __future__ import annotations

import csv
import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

logger = logging.getLogger(__name__)

PROJECT_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_DIR / "results"


def write_figure_and_table(
    figure, rows: list[dict], name: str, destinations: list[Path]
) -> list[Path]:
    """Save ``<name>.png`` and ``<name>.csv`` into every destination directory.

    Parameters
    ----------
    figure : matplotlib.figure.Figure
        Figure to save; it is closed afterwards.
    rows : list[dict]
        Table rows with identical keys, written as CSV next to the figure.
    name : str
        File stem.
    destinations : list[pathlib.Path]
        Directories (created if missing), e.g. a run directory and ``results/``.

    Returns
    -------
    list[pathlib.Path]
        Paths written.
    """
    if not rows:
        raise ValueError(f"No table rows for {name}")
    written = []
    figure.tight_layout()
    for directory in destinations:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        figure_path = directory / f"{name}.png"
        figure.savefig(figure_path, dpi=200)
        table_path = directory / f"{name}.csv"
        with table_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        written += [figure_path, table_path]
        logger.info("ARTIFACT_WRITTEN | path=%s | path=%s", figure_path, table_path)
    plt.close(figure)
    return written
