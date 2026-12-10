"""Draw the Fig. 4, Fig. 5 and Fig. 7 analogues from completed sweeps.

Each figure is saved as PNG and PDF into its sweep directory and into
``--results-dir``.

Usage, from the repository root::

    .venv/bin/python papers/sqfl_satellite_ground/utils/plot_figures.py \
        --e1 papers/sqfl_satellite_ground/outdir/sweeps/e1_main \
        --e2 papers/sqfl_satellite_ground/outdir/sweeps/e2_main \
        --e3 papers/sqfl_satellite_ground/outdir/sweeps/e3_main \
        --results-dir papers/sqfl_satellite_ground/results

Any of ``--e1``, ``--e2``, ``--e3`` may be omitted to draw only the others.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = PROJECT_DIR.parents[1]
sys.path[:0] = [str(PROJECT_DIR), str(REPO_ROOT)]

from lib.plotting import plot_fig4, plot_fig5, plot_fig7  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--e1", type=Path, help="e1_main sweep directory (Fig. 4)")
    parser.add_argument("--e2", type=Path, help="e2_main sweep directory (Fig. 5)")
    parser.add_argument("--e3", type=Path, help="e3_main sweep directory (Fig. 7)")
    parser.add_argument("--results-dir", type=Path, required=True)
    args = parser.parse_args()
    if not (args.e1 or args.e2 or args.e3):
        parser.error("give at least one of --e1, --e2, --e3")

    written = []
    for sweep_dir, plot in (
        (args.e1, plot_fig4),
        (args.e2, plot_fig5),
        (args.e3, plot_fig7),
    ):
        if sweep_dir is not None:
            written += plot(sweep_dir, [sweep_dir / "figures", args.results_dir])
    for path in written:
        print(path)


if __name__ == "__main__":
    main()
