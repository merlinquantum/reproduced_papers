"""Plot Fig. 3 expressibility of the 19 templates, n = 4, L = 1..5 (E2).

Usage (from the paper folder)::

    python utils/plot_fig3.py outdir/run_YYYYMMDD-HHMMSS

Writes ``<run>/figures/fig3_expressibility.png`` and ``results/fig3_expressibility.png``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lib.plotting import (  # noqa: E402
    load_metrics,
    plot_descriptor_by_layers,
    save_figure,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "run_dir", type=Path, help="Completed run directory containing metrics.json"
    )
    args = parser.parse_args()
    metrics = load_metrics(args.run_dir)
    for path in save_figure(
        plot_descriptor_by_layers(metrics, "expressibility"),
        args.run_dir,
        "fig3_expressibility",
    ):
        print(path)


if __name__ == "__main__":
    main()
