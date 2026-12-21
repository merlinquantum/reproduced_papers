"""Paired seed-level comparisons for the E1, E2/E4 and E3 main sweeps.

Reads each sweep's ``summary.json`` (written by ``utils/run_sweep.py``) and
compares methods on the same seeds with ``lib.analysis.paired_comparison``.
The comparison family is fixed in this file, so every reported test is listed
whether or not it turned out significant. Within each experiment family the
paired t-test p-values are also Holm-adjusted.

Usage, from the repository root::

    .venv/bin/python papers/sqfl_satellite_ground/utils/paired_statistics.py \
        --e1 papers/sqfl_satellite_ground/outdir/sweeps/e1_main \
        --e2 papers/sqfl_satellite_ground/outdir/sweeps/e2_main \
        --e3 papers/sqfl_satellite_ground/outdir/sweeps/e3_main \
        --out papers/sqfl_satellite_ground/results

Writes ``paired_statistics.json`` and ``paired_statistics.md`` to ``--out``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

PROJECT_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = PROJECT_DIR.parents[1]
sys.path[:0] = [str(PROJECT_DIR), str(REPO_ROOT)]

from lib.analysis import paired_comparison  # noqa: E402

RESULT_LABEL = "inferred-protocol, 5 seeds (0-4), final-round test accuracy"
SNRS_DB = (10.0, 12.5, 15.0, 17.5, 20.0)
ALPHAS = (0.1, 0.5, 1.0, 10.0)
# Each threshold setting as candidate keys; None means the key must be absent.
THRESHOLDS = {
    "literal": {"channel.threshold_mode": "literal"},
    "u'=1": {"channel.threshold_mode": "normalized", "channel.normalized_rate": 1.0},
    "u'=2": {"channel.threshold_mode": "normalized", "channel.normalized_rate": 2.0},
    "u'=3": {"channel.threshold_mode": "normalized", "channel.normalized_rate": 3.0},
}


def _matches(candidate: dict[str, Any], candidate_filter: dict[str, Any]) -> bool:
    for key, value in candidate_filter.items():
        if value is None:
            if key in candidate:
                return False
        elif candidate.get(key) != value:
            return False
    return True


def seed_values(
    summary: dict[str, Any], candidate_filter: dict[str, Any]
) -> dict[int, float]:
    """Return ``{seed: final test accuracy}`` of the one row matching the filter.

    Raises
    ------
    ValueError
        If no row or more than one row matches.
    """
    rows = [
        row for row in summary["rows"] if _matches(row["candidate"], candidate_filter)
    ]
    if len(rows) != 1:
        raise ValueError(
            f"Filter {candidate_filter} matched {len(rows)} rows, expected 1"
        )
    row = rows[0]
    return dict(zip(row["seeds"], row["test_values"], strict=True))


def holm_adjust(pvalues: list[float]) -> list[float]:
    """Holm step-down adjustment; NaN p-values are left as NaN and not counted."""
    indexed = [(p, i) for i, p in enumerate(pvalues) if p == p]
    indexed.sort()
    adjusted = [float("nan")] * len(pvalues)
    running_max = 0.0
    total = len(indexed)
    for rank, (pvalue, index) in enumerate(indexed):
        running_max = max(running_max, min(1.0, (total - rank) * pvalue))
        adjusted[index] = running_max
    return adjusted


def e1_comparisons() -> list[dict[str, Any]]:
    proposed = {"config": "configs/e1_proposed_original.json"}
    quantum_fl = {"config": "configs/e1_quantum_fl_original.json"}
    classical_scsd = {
        "config": "configs/e1_classical_slimfl_classical.json",
        "federated.scheme": None,
    }
    classical_single = {
        "config": "configs/e1_classical_slimfl_classical.json",
        "federated.scheme": "single_message",
    }
    pairs = (
        ("Proposed - Quantum FL", proposed, quantum_fl),
        ("Classical SC/SD - Classical single", classical_scsd, classical_single),
        ("Proposed - Classical SC/SD", proposed, classical_scsd),
    )
    comparisons = []
    for threshold_name, threshold in THRESHOLDS.items():
        for snr in SNRS_DB:
            setting = {**threshold, "channel.avg_snr_db": snr}
            for name, method_a, method_b in pairs:
                comparisons.append(
                    {
                        "name": name,
                        "setting": f"{threshold_name}, {snr:g} dB",
                        "a": {**method_a, **setting},
                        "b": {**method_b, **setting},
                    }
                )
    return comparisons


def e2_comparisons() -> list[dict[str, Any]]:
    sixteen = {"dataset.image_shape": None}
    proposed = {"config": "configs/e2_proposed_original.json", **sixteen}
    quantum_fl = {"config": "configs/e2_quantum_fl_original.json", **sixteen}
    classical = {"config": "configs/e2_classical_slimfl_classical.json"}
    linear_tuned = {"config": "configs/e2_linear_classical.json", "training.lr": 0.03}
    linear_paper = {"config": "configs/e2_linear_classical.json", "training.lr": 0.01}
    joint = {"config": "configs/e4_joint_original.json"}
    angle_only = {"config": "configs/e4_angle_only_original.json"}
    proposed_8 = {
        "config": "configs/e2_proposed_original.json",
        "dataset.image_shape": [4, 2],
    }
    quantum_fl_8 = {
        "config": "configs/e2_quantum_fl_original.json",
        "dataset.image_shape": [4, 2],
    }
    setting = "alpha 100, 20 dB, literal"
    pairs = (
        ("E2 Proposed - Quantum FL", proposed, quantum_fl),
        ("E2 Proposed - Classical SlimFL w4", proposed, classical),
        ("E2 Quantum FL - Classical SlimFL w4", quantum_fl, classical),
        ("E2 Proposed - Linear (lr 0.03)", proposed, linear_tuned),
        ("E2 Proposed - Linear (lr 0.01)", proposed, linear_paper),
        ("E4 Pole-to-angle - Joint", proposed, joint),
        ("E4 Pole-to-angle - Angle-only", proposed, angle_only),
        ("Encoder: Proposed 8-feature - 16-feature", proposed_8, proposed),
        ("Encoder: Quantum FL 8-feature - 16-feature", quantum_fl_8, quantum_fl),
    )
    return [{"name": n, "setting": setting, "a": a, "b": b} for n, a, b in pairs]


def e3_comparisons() -> list[dict[str, Any]]:
    standalone = {"config": "configs/e3_standalone_original.json"}
    comparisons = []
    for threshold_name in ("literal", "u'=2"):
        threshold = THRESHOLDS[threshold_name]
        proposed = {"config": "configs/e3_proposed_original.json", **threshold}
        quantum_fl = {"config": "configs/e3_quantum_fl_original.json", **threshold}
        classical = {
            "config": "configs/e3_classical_slimfl_classical.json",
            **threshold,
        }
        pairs = (
            ("Proposed - Quantum FL", proposed, quantum_fl),
            ("Proposed - Classical SlimFL w4", proposed, classical),
            ("Proposed - Standalone", proposed, standalone),
        )
        for alpha in ALPHAS:
            for name, method_a, method_b in pairs:
                comparisons.append(
                    {
                        "name": name,
                        "setting": f"{threshold_name}, 20 dB, alpha {alpha:g}",
                        "a": {**method_a, "dataset.dirichlet_alpha": alpha},
                        "b": {**method_b, "dataset.dirichlet_alpha": alpha},
                    }
                )
    return comparisons


def run_family(
    summary: dict[str, Any], comparisons: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    results = []
    for comparison in comparisons:
        values_a = seed_values(summary, comparison["a"])
        values_b = seed_values(summary, comparison["b"])
        stats = paired_comparison(values_a, values_b)
        results.append(
            {
                "name": comparison["name"],
                "setting": comparison["setting"],
                "mean_a": sum(values_a.values()) / len(values_a),
                "mean_b": sum(values_b.values()) / len(values_b),
                **stats,
            }
        )
    adjusted = holm_adjust([row["t_pvalue"] for row in results])
    for row, holm in zip(results, adjusted, strict=True):
        row["t_pvalue_holm"] = holm
    return results


def _format_p(value: float) -> str:
    return "n/a" if value != value else f"{value:.3g}"


def to_markdown(families: dict[str, list[dict[str, Any]]]) -> str:
    lines = [
        "# Paired seed-level comparisons",
        "",
        f"Result label: `{RESULT_LABEL}`. Difference = A - B on the same seeds;",
        "std is the sample std of the per-seed differences. `t p` is the two-sided",
        "paired t-test, `Holm` its Holm adjustment within the experiment family,",
        "`Wilcoxon p` the exact signed-rank test (n = 5: smallest possible",
        "two-sided p is 0.0625, so it can never fall below 0.05).",
    ]
    for family, rows in families.items():
        lines += [
            "",
            f"## {family}",
            "",
            "| Comparison (A - B) | Setting | Mean A | Mean B | Diff | Std diff | t p | Holm | Wilcoxon p |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for row in rows:
            lines.append(
                f"| {row['name']} | {row['setting']} | {row['mean_a']:.4f} | "
                f"{row['mean_b']:.4f} | {row['mean_difference']:+.4f} | "
                f"{row['std_difference']:.4f} | {_format_p(row['t_pvalue'])} | "
                f"{_format_p(row['t_pvalue_holm'])} | {_format_p(row['wilcoxon_pvalue'])} |"
            )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--e1", type=Path, required=True, help="e1_main sweep directory"
    )
    parser.add_argument(
        "--e2", type=Path, required=True, help="e2_main sweep directory"
    )
    parser.add_argument(
        "--e3", type=Path, required=True, help="e3_main sweep directory"
    )
    parser.add_argument("--out", type=Path, required=True, help="output directory")
    args = parser.parse_args()

    families = {}
    for family, sweep_dir, builder in (
        ("E1 (Fig. 4): SNR and threshold, alpha 100", args.e1, e1_comparisons),
        ("E2/E4 (Fig. 5 and ablations)", args.e2, e2_comparisons),
        ("E3 (Fig. 7): non-IID alpha, 20 dB", args.e3, e3_comparisons),
    ):
        summary = json.loads((sweep_dir / "summary.json").read_text())
        if summary["verdict"] != "COMPLETE SWEEP":
            raise ValueError(
                f"{sweep_dir} verdict is {summary['verdict']}, expected COMPLETE SWEEP"
            )
        families[family] = run_family(summary, builder())

    args.out.mkdir(parents=True, exist_ok=True)
    payload = {
        "result_label": RESULT_LABEL,
        "sweeps": {"e1": str(args.e1), "e2": str(args.e2), "e3": str(args.e3)},
        "families": families,
    }
    (args.out / "paired_statistics.json").write_text(
        json.dumps(payload, indent=2) + "\n"
    )
    (args.out / "paired_statistics.md").write_text(to_markdown(families))


if __name__ == "__main__":
    main()
