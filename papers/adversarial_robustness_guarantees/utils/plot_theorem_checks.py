"""Plot the analytic checks (E2, E4, E5, E6) from the green and E6 sweeps.

Usage
-----
    python utils/plot_theorem_checks.py --sweep-dir <green sweep> [--failure-rate-sweep-dir <E6 rate sweep>] --scope <label>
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
    parser.add_argument("--failure-rate-sweep-dir", type=Path, default=None)
    parser.add_argument("--scope", required=True, help="result-scope label")
    args = parser.parse_args()
    for path in plotting.plot_theorem_checks(
        args.sweep_dir, args.failure_rate_sweep_dir, args.scope
    ):
        print(path)


if __name__ == "__main__":
    main()
