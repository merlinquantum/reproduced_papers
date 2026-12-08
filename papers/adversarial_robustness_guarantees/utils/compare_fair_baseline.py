"""Build the Phase 05 comparison table from an E14 sweep (structured artifacts only).

Usage (from the paper folder)::

    python utils/compare_fair_baseline.py outdir/sweeps/e14_matched_attack_gpu_<stamp> \
        --out results/fair_comparison

Writes ``comparison.json`` and ``comparison.md`` to ``--out`` and prints the
coverage line and the decision outcomes.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PROJECT_DIR.parents[1]), str(PROJECT_DIR.parent)]

from adversarial_robustness_guarantees.lib.comparison_table import (  # noqa: E402
    build_comparison,
    markdown_tables,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("sweep_dir", type=Path, help="E14 sweep directory")
    parser.add_argument(
        "--sweeps-root",
        type=Path,
        default=PROJECT_DIR / "outdir" / "sweeps",
        help="Folder holding the Phase 03-04 context sweeps",
    )
    parser.add_argument("--out", type=Path, required=True, help="Output folder")
    args = parser.parse_args()
    comparison = build_comparison(args.sweep_dir, args.sweeps_root)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "comparison.json").write_text(json.dumps(comparison, indent=2) + "\n")
    (args.out / "comparison.md").write_text(markdown_tables(comparison))
    coverage = comparison["coverage"]
    print(
        f"sweep {coverage['sweep_status']}; complete={coverage['complete']}; "
        f"accepted={coverage['accepted_records']}; excluded={len(coverage['excluded_classifiers'])}; "
        f"problems={coverage['problems']}"
    )
    for name, decision in comparison["decisions"].items():
        print(
            f"{name}: {decision['outcome']} ({len(decision['deep_cells'])} deep cells)"
        )


if __name__ == "__main__":
    main()
