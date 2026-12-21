"""Compare the photonic QCNN stride runs with Phase 3 and the paper (Phase 4, P1).

Reads the merged ``photonic_stride_accuracy`` summary (``utils/merge_shards.py``)
and the Phase 3 ``table3_summary.csv`` (exact QCNNFS means), and applies the
tolerance declared in LOG.md: the photonic conv-stride-1 model (pooling 2, the
geometry of the paper's (1,2) cell) preserves the original behaviour if its
5-seed mean ``test_subset`` accuracy is within 5 percentage points of the
Phase 3 exact-QCNNFS (1,2) mean, or above it. Writes ``photonic_stride.json``
and ``photonic_stride.md`` to every ``--out`` directory.

Usage (from the repository root)::

    python papers/flexible_QCNN/utils/report_photonic_stride.py \
        --merged <merged stride dir> --table3 papers/flexible_QCNN/results/table3_summary.csv \
        --out <merged stride dir> papers/flexible_QCNN/results
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
from pathlib import Path

from scipy import stats

PROJECT_DIR = Path(__file__).resolve().parents[1]
for import_root in (PROJECT_DIR.parents[1], PROJECT_DIR):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

from lib.runner import PAPER_TABLE3  # noqa: E402

TOLERANCE_PP = 5.0
SCOPE_LABEL = "MerLin adaptation (simulated photonic QCNN); not the paper's QCNNFS"


def _t_interval(values: list[float]) -> tuple[float, float]:
    mean = statistics.fmean(values)
    half = (
        stats.t.ppf(0.975, len(values) - 1)
        * statistics.stdev(values)
        / math.sqrt(len(values))
    )
    return 100 * mean, 100 * half


def report(merged: dict, table3_csv: Path) -> dict:
    exact = {}
    with table3_csv.open() as handle:
        for row in csv.DictReader(handle):
            if row["figure"] == "accuracy" and row["series_or_setting"].startswith(
                "Linear CPNN"
            ):
                exact[(row["pair"], row["stride"])] = float(row["mean_pct"])
    rows = []
    for summary in merged["summary"]:
        mean, half = _t_interval(summary["values"])
        rows.append(
            {
                "pair": summary["pair"],
                "conv_stride_pool": summary["stride"],
                "split": summary["split"],
                "mean_pct": mean,
                "ci95_half_pct": half,
                "n": summary["n"],
                "values_pct": [100 * v for v in summary["values"]],
            }
        )
    checks = []
    for pair in sorted({r["pair"] for r in rows}):
        photonic = next(
            r
            for r in rows
            if r["pair"] == pair
            and r["conv_stride_pool"] == "1-2"
            and r["split"] == "test_subset"
        )
        reference = exact[(pair, "1-2")]
        difference = photonic["mean_pct"] - reference
        stride2 = next(
            r
            for r in rows
            if r["pair"] == pair
            and r["conv_stride_pool"] == "2-2"
            and r["split"] == "test_subset"
        )
        checks.append(
            {
                "pair": pair,
                "photonic_stride1_pct": photonic["mean_pct"],
                "phase3_exact_qcnnfs_1_2_pct": reference,
                "paper_1_2_pct": PAPER_TABLE3[pair]["1-2"],
                "difference_pp": difference,
                "preserved": difference >= -TOLERANCE_PP,
                "photonic_stride2_pct": stride2["mean_pct"],
                "best_photonic_conv_stride": 2
                if stride2["mean_pct"] > photonic["mean_pct"]
                else 1,
            }
        )
    return {
        "scope": SCOPE_LABEL,
        "tolerance_pp": TOLERANCE_PP,
        "rows": rows,
        "checks": checks,
    }


def _markdown(result: dict) -> str:
    lines = [
        f"# Photonic QCNN on the Table III task ({result['scope']})",
        "",
        "| Pair | Conv stride, pool | Split | Mean (%) | 95 % CI half-width | n |",
        "|---|---|---|---|---|---|",
    ]
    for r in sorted(
        result["rows"], key=lambda r: (r["pair"], r["split"], r["conv_stride_pool"])
    ):
        lines.append(
            f"| {r['pair']} | {r['conv_stride_pool']} | {r['split']} | "
            f"{r['mean_pct']:.2f} | {r['ci95_half_pct']:.2f} | {r['n']} |"
        )
    lines += [
        "",
        f"Tolerance: photonic conv stride 1 within -{result['tolerance_pp']:.0f} pp of Phase 3 "
        "exact QCNNFS (1,2), or above.",
        "",
        "| Pair | Photonic s=1 | Phase 3 exact QCNNFS (1,2) | Paper (1,2) | Difference (pp) | "
        "Preserved | Photonic s=2 | Best photonic stride |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for c in result["checks"]:
        lines.append(
            f"| {c['pair']} | {c['photonic_stride1_pct']:.2f} | "
            f"{c['phase3_exact_qcnnfs_1_2_pct']:.2f} | {c['paper_1_2_pct']:.2f} | "
            f"{c['difference_pp']:+.2f} | {c['preserved']} | {c['photonic_stride2_pct']:.2f} | "
            f"{c['best_photonic_conv_stride']} |"
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--merged", type=Path, required=True)
    parser.add_argument("--table3", type=Path, required=True)
    parser.add_argument("--out", type=Path, nargs="+", required=True)
    args = parser.parse_args(argv)
    merged = json.loads((args.merged / "merged_summary.json").read_text())
    if merged["verdict"] != "COMPLETE SWEEP":
        raise ValueError(f"Merged stride sweep is {merged['verdict']}")
    result = report(merged, args.table3)
    for out in args.out:
        out.mkdir(parents=True, exist_ok=True)
        (out / "photonic_stride.json").write_text(json.dumps(result, indent=2) + "\n")
        (out / "photonic_stride.md").write_text(_markdown(result))
    print(_markdown(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
