"""Plot Fig. 8 circuit 6 descriptors against sample size (E9).

Usage (from the paper folder)::

    python utils/plot_fig8.py outdir/run_YYYYMMDD-HHMMSS

Writes ``<run>/figures/fig8_sample_size.png`` and ``results/fig8_sample_size.png``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lib.plotting import load_metrics, plot_fig8_sample_size, save_figure  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "run_dir", type=Path, help="Completed run directory containing metrics.json"
    )
    args = parser.parse_args()
    metrics = load_metrics(args.run_dir)
    for path in save_figure(
        plot_fig8_sample_size(metrics), args.run_dir, "fig8_sample_size"
    ):
        print(path)


if __name__ == "__main__":
    main()
