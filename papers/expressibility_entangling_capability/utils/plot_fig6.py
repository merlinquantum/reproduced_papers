"""Plot Fig. 6 expressibility versus entangling capability landscape at L = 1 (E6).

Usage (from the paper folder)::

    python utils/plot_fig6.py outdir/run_YYYYMMDD-HHMMSS

Writes ``<run>/figures/fig6_landscape.png`` and ``results/fig6_landscape.png``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lib.plotting import load_metrics, plot_fig6_landscape, save_figure  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "run_dir", type=Path, help="Completed run directory containing metrics.json"
    )
    args = parser.parse_args()
    metrics = load_metrics(args.run_dir)
    for path in save_figure(
        plot_fig6_landscape(metrics), args.run_dir, "fig6_landscape"
    ):
        print(path)


if __name__ == "__main__":
    main()
