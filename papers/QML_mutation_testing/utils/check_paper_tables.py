"""Check the arithmetic of the paper's Tables I and II.

For every QNN row of Table I this prints the pooled killed / total, the
printed mutation score, whether they agree, the common factor of the row's
totals (its test-suite size) and the implied mutant count. It then prints
the derived comparison targets for the Iris / ZFeatureMap / RealAmplitudes
row that this reproduction targets.

Usage (from ``papers/QML_mutation_testing``)::

    python utils/check_paper_tables.py
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from lib.paper_reference import TABLE_I, pooled_score, row_reference, suite_size  # noqa: E402


def main() -> int:
    """Print the Table I consistency check and the Iris targets."""
    print(
        f"{'row':28s} {'pooled':>7s} {'printed':>8s} {'agree':>5s} {'suite':>5s} {'mutants':>7s}"
    )
    mismatches = 0
    for key, (cells, printed) in TABLE_I.items():
        pooled = 100 * pooled_score(cells)
        agree = abs(pooled - printed) < 0.01
        mismatches += not agree
        size = suite_size(cells)
        mutants = sum(total for _, total in cells) // size
        print(
            f"{'/'.join(key):28s} {pooled:7.2f} {printed:8.2f} {'yes' if agree else 'NO':>5s} {size:5d} {mutants:7d}"
        )
    print(
        f"\n{mismatches} of {len(TABLE_I)} rows: pooled killed/total differs from the printed MS"
    )
    reference = row_reference("iris")
    print(
        f"\nIris/ZFM/RA: suite {reference['suite_size']}, mutants {reference['mutants_new']} new / "
        f"{reference['mutants_prior']} prior, reduction {reference['reduction_factor']:.2f}x, "
        f"per-pair MS {reference['pair_score_new']:.4f} / {reference['pair_score_prior']:.4f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
