"""Plot Fig. 2d (attacks on trained MNIST classifiers) from an E10 sweep.

Usage
-----
    python utils/plot_fig2d_mnist.py --sweep-dir <E10 sweep> --scope <label>
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PAPER_DIR = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PAPER_DIR.parents[1]), str(PAPER_DIR.parent)]

from adversarial_robustness_guarantees.lib import plotting  # noqa: E402


def main() -> None:
    """Parse arguments and write the figure."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sweep-dir", type=Path, required=True)
    parser.add_argument("--scope", required=True, help="result-scope label")
    args = parser.parse_args()
    for path in plotting.plot_fig2d_mnist(args.sweep_dir, args.scope):
        print(path)


if __name__ == "__main__":
    main()
