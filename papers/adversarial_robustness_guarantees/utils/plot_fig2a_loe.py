"""Plot Fig. 2a (LOE vs depth) from an E7 sweep directory.

Usage
-----
    python utils/plot_fig2a_loe.py --sweep-dir <E7 sweep> [--control-sweep-dir <E7 Clifford sweep>] --scope <label>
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
    parser.add_argument("--control-sweep-dir", type=Path, default=None)
    parser.add_argument("--scope", required=True, help="result-scope label")
    args = parser.parse_args()
    for operator in ("W_univ", "Z_U"):
        for entropy in ("S1", "S2"):
            for path in plotting.plot_fig2a_loe(
                args.sweep_dir, args.scope, args.control_sweep_dir, operator, entropy
            ):
                print(path)


if __name__ == "__main__":
    main()
