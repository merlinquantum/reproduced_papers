"""Plot every figure available for one or more run directories.

Usage (from the paper folder)::

    .venv/bin/python utils/plot_results.py outdir/run_YYYYMMDD-HHMMSS [more run dirs] [--results results]

Figures are written to ``<run_dir>/figures/`` and ``results/`` as
``<variant>_<figure>.png``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lib.plotting import plot_run  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dirs", nargs="+", type=Path)
    parser.add_argument(
        "--results", type=Path, default=Path(__file__).resolve().parents[1] / "results"
    )
    args = parser.parse_args()
    for run_dir in args.run_dirs:
        for path in plot_run(run_dir, args.results):
            print(path)


if __name__ == "__main__":
    main()
