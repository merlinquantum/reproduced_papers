"""Plot Fig. 9 expressibility saturation, L = 1..10 (E10).

Usage (from the paper folder)::

    python utils/plot_fig9.py outdir/run_YYYYMMDD-HHMMSS

Writes ``<run>/figures/fig9_saturation.png`` and ``results/fig9_saturation.png``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lib.plotting import load_metrics, plot_fig9_saturation, save_figure  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "run_dir", type=Path, help="Completed run directory containing metrics.json"
    )
    args = parser.parse_args()
    metrics = load_metrics(args.run_dir)
    for path in save_figure(
        plot_fig9_saturation(metrics), args.run_dir, "fig9_saturation"
    ):
        print(path)


if __name__ == "__main__":
    main()
