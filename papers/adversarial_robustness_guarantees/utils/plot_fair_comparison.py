"""Plot the Phase 05 fair comparison from the comparison.json of compare_fair_baseline.py.

Usage
-----
    python utils/plot_fair_comparison.py --comparison-json results/fair_comparison/comparison.json \
        --out results/fair_comparison/fair_comparison.png --scope "<label>"
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PAPER_DIR = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PAPER_DIR.parents[1]), str(PAPER_DIR.parent)]

from adversarial_robustness_guarantees.lib import plotting  # noqa: E402


def main() -> None:
    """Parse arguments and write the figure."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--comparison-json", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--scope", required=True, help="result-scope label")
    args = parser.parse_args()
    comparison = json.loads(args.comparison_json.read_text())
    print(plotting.plot_fair_comparison(comparison, args.out, args.scope))


if __name__ == "__main__":
    main()
