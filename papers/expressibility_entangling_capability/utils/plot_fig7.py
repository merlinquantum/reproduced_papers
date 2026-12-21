"""Plot Fig. 7 descriptors at n = 6, 8 and L = 1, 2 (E8).

Usage (from the paper folder)::

    python utils/plot_fig7.py outdir/run_YYYYMMDD-HHMMSS

Writes ``<run>/figures/fig7_widths.png`` and ``results/fig7_widths.png``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lib.plotting import load_metrics, plot_fig7_widths, save_figure  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "run_dir", type=Path, help="Completed run directory containing metrics.json"
    )
    args = parser.parse_args()
    metrics = load_metrics(args.run_dir)
    for path in save_figure(plot_fig7_widths(metrics), args.run_dir, "fig7_widths"):
        print(path)


if __name__ == "__main__":
    main()
