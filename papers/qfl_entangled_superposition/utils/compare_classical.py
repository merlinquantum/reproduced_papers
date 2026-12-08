"""Phase 5 comparison table: gate model, MerLin adaptation and classical control.

Applies the protocol frozen in configs/sweeps/phase5_comparison_PLAN.md: test top-1
accuracy per depth, mean and sample std over seeds 0-4, paired t-test by seed,
tie tolerance 0.01. A difference is called ``supported`` only if
``|diff| > 0.01``, ``p < 0.05`` and ``|diff|`` exceeds the larger seed std of
the two systems; ``tie`` if ``|diff| <= 0.01``; otherwise
``no clear separation``.

Usage::

    python utils/compare_classical.py \\
        --classical <P5-M sweep dir> --gate-equal-tuning <S2b dir> \\
        --gate-paper-lr <S2c dir> --merlin-tuning <merlin_tuning dir> \\
        --merlin-analysis results/sweeps/merlin_tuning_analysis.json \\
        --out results/phase5_comparison
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from aggregate_sweep import get_metric, load_completed_runs  # noqa: E402

TIE_TOLERANCE = 0.01
SIGNIFICANCE = 0.05
ALPHA_TAGS = ("0.1", "1", "10")
L1, L3 = "final_test.accuracy[0]", "final_test.accuracy[-1]"

# Paper-reported values (not locally executed): Fig. 5 text, eSQFL at 17 dB.
PAPER_REPORTED = [
    {
        "system": "eSQFL (paper)",
        "setting": "alpha 1, 17 dB",
        "metric": "L3 accuracy",
        "value": 0.52,
    },
    {
        "system": "eSQFL (paper)",
        "setting": "alpha 0.1, 17 dB",
        "metric": "L3 accuracy",
        "value": 0.41,
    },
    {
        "system": "eSQFL (paper, Table II)",
        "setting": "unstated alpha, L=3, optimal nu",
        "metric": "L3 accuracy",
        "value": 0.558,
    },
]


class Source:
    """Completed runs of one sweep, checked against its plan."""

    def __init__(self, sweep_dir: Path, label: str, scope: str):
        self.sweep_dir = sweep_dir
        self.label = label
        self.scope = scope
        self.status, self.runs = load_completed_runs(sweep_dir)
        self.plan = json.loads((sweep_dir / "plan.json").read_text(encoding="utf-8"))
        self.seeds = self.plan["seeds"]
        expected = {(c["name"], s) for c in self.plan["candidates"] for s in self.seeds}
        missing = expected - set(self.runs)
        if missing:
            raise SystemExit(
                f"PARTIAL SWEEP {sweep_dir}: missing {sorted(missing)[:3]}"
            )

    def values(self, candidate: str, path: str) -> np.ndarray:
        return np.array(
            [get_metric(self.runs[(candidate, seed)], path) for seed in self.seeds]
        )

    def wall_clock(self, candidates: list[str]) -> dict:
        seconds = []
        for run in self.status["runs"]:
            if (
                run["status"] != "COMPLETED"
                or run["candidate"]["name"] not in candidates
            ):
                continue
            record = json.loads(
                (self.sweep_dir / run["run_status"]).read_text(encoding="utf-8")
            )
            start, end = (
                datetime.fromisoformat(record[key].replace("Z", "+00:00"))
                for key in ("started_at", "completed_at")
            )
            seconds.append((end - start).total_seconds())
        array = np.array(seconds)
        return {
            "runs": len(array),
            "mean_s": float(array.mean()),
            "std_s": float(array.std(ddof=1)),
            "workers": self.plan["workers"],
        }


def verdict(difference: float, p_value: float, larger_std: float) -> str:
    if abs(difference) <= TIE_TOLERANCE:
        return "tie"
    if p_value < SIGNIFICANCE and abs(difference) > larger_std:
        return "supported"
    return "no clear separation"


def paired(name, role, status, source_a, cand_a, source_b, cand_b, path) -> dict:
    if source_a.seeds != source_b.seeds:
        raise SystemExit(f"{name}: seed sets differ")
    a, b = source_a.values(cand_a, path), source_b.values(cand_b, path)
    difference = a - b
    p_value = float(stats.ttest_rel(a, b).pvalue)
    larger_std = max(a.std(ddof=1), b.std(ddof=1))
    mean_difference = float(difference.mean())
    return {
        "comparison": name,
        "role": role,
        "commensurability": status,
        "a": f"{source_a.label}:{cand_a}",
        "b": f"{source_b.label}:{cand_b}",
        "metric": path,
        "mean_a": float(a.mean()),
        "std_a": float(a.std(ddof=1)),
        "mean_b": float(b.mean()),
        "std_b": float(b.std(ddof=1)),
        "diff": mean_difference,
        "p": p_value,
        "a_wins": int((difference > 0).sum()),
        "n": len(difference),
        "verdict": verdict(mean_difference, p_value, larger_std),
    }


def snr_slope_comparison(gate: Source, classical: Source) -> dict:
    """Difference of paired L3 slopes (19 dB - 11 dB) at alpha 0.1."""
    gate_slope = gate.values("esqfl_snr19_a0.1", L3) - gate.values(
        "esqfl_snr11_a0.1", L3
    )
    classical_slope = classical.values("classical_snr19_a0.1", L3) - classical.values(
        "classical_snr11_a0.1", L3
    )
    difference = gate_slope - classical_slope
    p_value = float(stats.ttest_rel(gate_slope, classical_slope).pvalue)
    larger_std = max(gate_slope.std(ddof=1), classical_slope.std(ddof=1))
    return {
        "comparison": "snr_slope_L3_a0.1: eSQFL (S2b) vs classical",
        "role": "primary (C1)",
        "commensurability": "COMMENSURABLE",
        "a": "eSQFL S2b L3(19 dB) - L3(11 dB)",
        "b": "classical L3(19 dB) - L3(11 dB)",
        "metric": L3,
        "mean_a": float(gate_slope.mean()),
        "std_a": float(gate_slope.std(ddof=1)),
        "mean_b": float(classical_slope.mean()),
        "std_b": float(classical_slope.std(ddof=1)),
        "diff": float(difference.mean()),
        "p": p_value,
        "a_wins": int((difference > 0).sum()),
        "n": len(difference),
        "verdict": verdict(float(difference.mean()), p_value, larger_std),
    }


def system_rows(sources: dict, merlin_selected: dict) -> list[dict]:
    rows = []
    specs = []
    for alpha in ALPHA_TAGS:
        specs += [
            ("eSQFL", "paper method", "equal_tuning", f"esqfl_snr17_a{alpha}", alpha),
            (
                "Vanilla QFL",
                "paper baseline",
                "equal_tuning",
                f"vanilla_qfl_snr17_a{alpha}",
                alpha,
            ),
            (
                "Vanilla SQNN",
                "paper baseline",
                "equal_tuning",
                f"vanilla_sqnn_snr17_a{alpha}",
                alpha,
            ),
            ("eSQFL", "paper method", "paper_lr", f"esqfl_snr17_a{alpha}", alpha),
            (
                "Vanilla QFL",
                "paper baseline",
                "paper_lr",
                f"vanilla_qfl_snr17_a{alpha}",
                alpha,
            ),
            (
                "Classical ring_residual",
                "additional fair baseline",
                "classical",
                f"classical_snr17_a{alpha}",
                alpha,
            ),
        ]
    for scheme, name in merlin_selected.items():
        specs.append((f"MerLin {scheme}", "photonic adaptation", "merlin", name, "10"))
    for system, role, key, candidate, alpha in specs:
        source = sources[key]
        row = {
            "system": system,
            "role": role,
            "provenance": f"local, {source.label}",
            "scope": source.scope,
            "setting": f"alpha {alpha}, 17 dB",
            "candidate": candidate,
            "successful_runs": len(source.seeds),
            "expected_runs": len(source.seeds),
            "parameters": 36,
        }
        for depth, path in (("L1", L1), ("L2", "final_test.accuracy[1]"), ("L3", L3)):
            values = source.values(candidate, path)
            row[f"test_acc_{depth}"] = float(values.mean())
            row[f"test_acc_{depth}_std"] = float(values.std(ddof=1))
        row["wall_clock"] = source.wall_clock([candidate])
        rows.append(row)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--classical", type=Path, required=True)
    parser.add_argument("--gate-equal-tuning", type=Path, required=True)
    parser.add_argument("--gate-paper-lr", type=Path, required=True)
    parser.add_argument("--merlin-tuning", type=Path, required=True)
    parser.add_argument("--merlin-analysis", type=Path, required=True)
    parser.add_argument(
        "--out", type=Path, required=True, help="Output path without suffix"
    )
    args = parser.parse_args()

    sources = {
        "classical": Source(
            args.classical,
            "P5-M",
            "preliminary, 5 seeds, lr 0.2 (validation-selected, P5-T)",
        ),
        "equal_tuning": Source(
            args.gate_equal_tuning,
            "S2b",
            "preliminary, 5 seeds, lr 0.2 (validation-selected, D2), uniform init",
        ),
        "paper_lr": Source(
            args.gate_paper_lr,
            "S2c",
            "preliminary, 5 seeds, paper lr 0.01, near-identity init (not tuned)",
        ),
        "merlin": Source(
            args.merlin_tuning,
            "merlin_tuning",
            "adaptation, preliminary, 5 seeds, validation-selected over a x lr x encoding",
        ),
    }
    analysis = json.loads(args.merlin_analysis.read_text(encoding="utf-8"))
    merlin_selected = {k: v["selected"] for k, v in analysis["schemes"].items()}

    classical, gate, gate_paper_lr, merlin = (
        sources[k] for k in ("classical", "equal_tuning", "paper_lr", "merlin")
    )
    comparisons = []
    for alpha in ALPHA_TAGS:
        c = f"classical_snr17_a{alpha}"
        for depth_name, path in (("L1", L1), ("L3", L3)):
            comparisons.append(
                paired(
                    f"eSQFL vs classical a{alpha} {depth_name}",
                    "primary (C2)",
                    "COMMENSURABLE",
                    gate,
                    f"esqfl_snr17_a{alpha}",
                    classical,
                    c,
                    path,
                )
            )
        comparisons.append(
            paired(
                f"Vanilla QFL vs classical a{alpha} L3",
                "primary (C2)",
                "COMMENSURABLE",
                gate,
                f"vanilla_qfl_snr17_a{alpha}",
                classical,
                c,
                L3,
            )
        )
        comparisons.append(
            paired(
                f"Vanilla SQNN vs classical a{alpha} L3",
                "primary (C3 context)",
                "COMMENSURABLE",
                gate,
                f"vanilla_sqnn_snr17_a{alpha}",
                classical,
                c,
                L3,
            )
        )
        comparisons.append(
            paired(
                f"eSQFL (paper lr) vs classical a{alpha} L3",
                "secondary, unequal tuning",
                "PARTIALLY_COMMENSURABLE",
                gate_paper_lr,
                f"esqfl_snr17_a{alpha}",
                classical,
                c,
                L3,
            )
        )
        comparisons.append(
            paired(
                f"Vanilla QFL (paper lr) vs classical a{alpha} L3",
                "secondary, unequal tuning",
                "PARTIALLY_COMMENSURABLE",
                gate_paper_lr,
                f"vanilla_qfl_snr17_a{alpha}",
                classical,
                c,
                L3,
            )
        )
    comparisons.append(snr_slope_comparison(gate, classical))
    for scheme, name in merlin_selected.items():
        for depth_name, path in (("L1", L1), ("L3", L3)):
            comparisons.append(
                paired(
                    f"MerLin {scheme} vs classical a10 {depth_name}",
                    "MerLin adaptation",
                    "PARTIALLY_COMMENSURABLE",
                    merlin,
                    name,
                    classical,
                    "classical_snr17_a10",
                    path,
                )
            )

    result = {
        "protocol": "configs/sweeps/phase5_comparison_PLAN.md; test top-1 accuracy, mean +- sample std over seeds 0-4, paired t-test, tie tolerance 0.01, supported iff |diff|>0.01 and p<0.05 and |diff| > larger seed std",
        "hardware": {
            "machine": platform.machine(),
            "system": f"{platform.system()} {platform.release()}",
            "processor": platform.processor(),
            "note": "all sweeps on this local CPU, 5 concurrent workers per sweep; wall-clock includes contention between workers",
        },
        "sources": {k: str(v.sweep_dir) for k, v in sources.items()},
        "paper_reported": PAPER_REPORTED,
        "systems": system_rows(sources, merlin_selected),
        "comparisons": comparisons,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.with_suffix(".json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )

    lines = [
        "# Phase 5 comparison (generated by utils/compare_classical.py)",
        "",
        "| System | Role | Provenance | Scope | Setting | Runs | L1 | L3 | Params | Wall-clock per run (s) |",
        "|---|---|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in result["systems"]:
        wall = row["wall_clock"]
        lines.append(
            f"| {row['system']} | {row['role']} | {row['provenance']} | {row['scope']} | {row['setting']} | "
            f"{row['successful_runs']}/{row['expected_runs']} | {row['test_acc_L1']:.3f} +- {row['test_acc_L1_std']:.3f} | "
            f"{row['test_acc_L3']:.3f} +- {row['test_acc_L3_std']:.3f} | {row['parameters']} | {wall['mean_s']:.1f} +- {wall['std_s']:.1f} |"
        )
    for paper in PAPER_REPORTED:
        lines.append(
            f"| {paper['system']} | paper method | paper-reported | single run | {paper['setting']} | n/a | - | {paper['value']:.3f} | 36 | n/a |"
        )
    lines += [
        "",
        "| Comparison | Role | Status | A | B | mean A | mean B | diff | p | A wins | Verdict |",
        "|---|---|---|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for c in comparisons:
        lines.append(
            f"| {c['comparison']} | {c['role']} | {c['commensurability']} | {c['a']} | {c['b']} | "
            f"{c['mean_a']:.3f} +- {c['std_a']:.3f} | {c['mean_b']:.3f} +- {c['std_b']:.3f} | {c['diff']:+.3f} | {c['p']:.3g} | {c['a_wins']}/{c['n']} | {c['verdict']} |"
        )
    args.out.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
