"""Draw the Phase 4 comparison of the gate sQNN with both MerLin adaptations.

The figure is saved as PNG and PDF into ``--results-dir`` and into
``outdir/sweeps/merlin_mixing_e2/figures``.

Usage, from the repository root::

    .venv/bin/python papers/sqfl_satellite_ground/utils/plot_photonic.py \
        --sweeps-dir papers/sqfl_satellite_ground/outdir/sweeps \
        --results-dir papers/sqfl_satellite_ground/results
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = PROJECT_DIR.parents[1]
sys.path[:0] = [str(PROJECT_DIR), str(REPO_ROOT)]

from lib.plotting import plot_photonic  # noqa: E402

SWEEP_NAMES = {
    "e1": {"gate": "e1_main", "dual_rail": "merlin_e1", "mixing": "merlin_mixing_e1"},
    "e2": {"gate": "e2_main", "dual_rail": "merlin_e2", "mixing": "merlin_mixing_e2"},
    "e3": {"gate": "e3_main", "dual_rail": "merlin_e3", "mixing": "merlin_mixing_e3"},
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--sweeps-dir",
        type=Path,
        required=True,
        help="directory holding the nine sweeps",
    )
    parser.add_argument("--results-dir", type=Path, required=True)
    args = parser.parse_args()
    sweeps = {
        experiment: {
            family: args.sweeps_dir / name for family, name in families.items()
        }
        for experiment, families in SWEEP_NAMES.items()
    }
    output_dirs = [args.results_dir, args.sweeps_dir / "merlin_mixing_e2" / "figures"]
    for path in plot_photonic(sweeps, output_dirs):
        print(path)


if __name__ == "__main__":
    main()
