"""Plot Fig. 1 single-qubit expressibility and frame potentials (E1).

Usage (from the paper folder)::

    python utils/plot_fig1.py outdir/run_YYYYMMDD-HHMMSS

Writes ``<run>/figures/fig1_single_qubit.png`` and ``results/fig1_single_qubit.png``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lib.plotting import load_metrics, plot_fig1, save_figure  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "run_dir", type=Path, help="Completed run directory containing metrics.json"
    )
    args = parser.parse_args()
    metrics = load_metrics(args.run_dir)
    for path in save_figure(plot_fig1(metrics), args.run_dir, "fig1_single_qubit"):
        print(path)


if __name__ == "__main__":
    main()
