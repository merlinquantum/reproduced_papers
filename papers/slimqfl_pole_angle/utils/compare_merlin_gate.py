"""Compare the MerLin adaptation with the gate-model reproduction (Phase 4 plan).

Usage (repository root)::

    .venv/bin/python papers/slimqfl_pole_angle/utils/compare_merlin_gate.py \
        --sweeps-dir papers/slimqfl_pole_angle/outdir/sweeps \
        --out papers/slimqfl_pole_angle/results

Criteria (Phase 4 adaptation plan): (a) every predeclared paired
comparison has the same verdict class in both models ("tie" = 95 % CI contains
0 and |difference| < 0.03; "positive"/"negative" = CI excludes 0; otherwise
"inconclusive"); (b) |MerLin - gate| <= 0.05 for the SlimQFL and Vanilla QFL
mean accuracy at each noise level. Writes ``merlin_vs_gate.json`` and
``merlin_vs_gate.md`` and a figure ``fig_merlin_vs_gate.{png,pdf}``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path[:0] = [
    str(PROJECT_DIR),
    str(PROJECT_DIR.parents[1]),
    str(PROJECT_DIR / "utils"),
]

from lib.analysis import paired_comparison  # noqa: E402
from lib.experiment_logging import write_json  # noqa: E402
from report_results import (  # noqa: E402
    NOISE_LEVELS,
    collect,
    find,
    fmt_pair,
    metric_by_seed,
)

TIE_GAP = 0.03
LEVEL_TOLERANCE = 0.05
METHOD_COLORS = {
    "slimqfl": "#257de0",
    "vanilla_qfl": "#f47230",
    "slimqfl_pole": "#00b894",
}
METHOD_LABELS = {
    "slimqfl": "SlimQFL",
    "vanilla_qfl": "Vanilla QFL",
    "slimqfl_pole": "SlimQFL-Pole",
}


def verdict_class(pair: dict) -> str:
    """Classify a paired difference as tie, positive, negative or inconclusive."""
    low, high, mean = pair["ci95_low"], pair["ci95_high"], pair["mean_difference"]
    if low <= 0 <= high:
        return "tie" if abs(mean) < TIE_GAP else "inconclusive"
    return "positive" if low > 0 else "negative"


def comparisons(e1_groups: dict, severe_groups: dict) -> dict:
    """Predeclared comparisons for one model family."""
    out = {}
    for noise in NOISE_LEVELS:
        slim = find(e1_groups, "slimqfl", noise=noise)
        vanilla = find(e1_groups, "vanilla_qfl", noise=noise)
        pole = find(e1_groups, "slimqfl_pole", noise=noise)
        out[f"slimqfl - vanilla_qfl @ {int(noise)} dB"] = paired_comparison(
            metric_by_seed(slim), metric_by_seed(vanilla)
        )
        out[f"slimqfl - slimqfl_pole @ {int(noise)} dB"] = paired_comparison(
            metric_by_seed(slim), metric_by_seed(pole)
        )
    per_group = find(
        severe_groups, "slimqfl", noise=-20.0, u_whole=9.0, aggregation="per_group"
    )
    vanilla = find(severe_groups, "vanilla_qfl", noise=-20.0, u_whole=9.0)
    out["slimqfl per_group - vanilla_qfl @ u9, -20 dB"] = paired_comparison(
        metric_by_seed(per_group), metric_by_seed(vanilla)
    )
    return out


def means(groups: dict) -> dict:
    """Mean metric of the three QSNN methods at each noise level."""
    return {
        method: {
            str(noise): float(
                np.mean(
                    list(metric_by_seed(find(groups, method, noise=noise)).values())
                )
            )
            for noise in NOISE_LEVELS
        }
        for method in METHOD_COLORS
    }


def main() -> int:
    """Write the comparison artifacts."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sweeps-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    sweeps = {
        name: collect(args.sweeps_dir / name)
        for name in ("e1_main", "s2_severe_outage", "merlin_e1")
    }
    for name, sweep in sweeps.items():
        if sweep["status"] != "COMPLETED":
            raise ValueError(f"Sweep {name} is {sweep['status']}, not COMPLETED")
    merlin = sweeps["merlin_e1"]["groups"]
    gate_cmp = comparisons(
        sweeps["e1_main"]["groups"], sweeps["s2_severe_outage"]["groups"]
    )
    merlin_cmp = comparisons(merlin, merlin)
    gate_means, merlin_means = means(sweeps["e1_main"]["groups"]), means(merlin)

    rows, sign_ok = [], True
    for key in gate_cmp:
        gate_class, merlin_class = (
            verdict_class(gate_cmp[key]),
            verdict_class(merlin_cmp[key]),
        )
        same = gate_class == merlin_class
        sign_ok &= same
        rows.append(
            {
                "comparison": key,
                "gate": gate_cmp[key],
                "merlin": merlin_cmp[key],
                "gate_class": gate_class,
                "merlin_class": merlin_class,
                "same_class": same,
            }
        )
    level_rows, level_ok = [], True
    for method in ("slimqfl", "vanilla_qfl"):
        for noise in NOISE_LEVELS:
            difference = (
                merlin_means[method][str(noise)] - gate_means[method][str(noise)]
            )
            within = abs(difference) <= LEVEL_TOLERANCE
            level_ok &= within
            level_rows.append(
                {
                    "method": method,
                    "noise_db": noise,
                    "difference": difference,
                    "within": within,
                }
            )
    preserved = bool(sign_ok and level_ok)
    write_json(
        args.out / "merlin_vs_gate.json",
        {
            "criteria": {"tie_gap": TIE_GAP, "level_tolerance": LEVEL_TOLERANCE},
            "comparisons": rows,
            "levels": level_rows,
            "gate_means": gate_means,
            "merlin_means": merlin_means,
            "same_verdict_classes": bool(sign_ok),
            "levels_within_tolerance": bool(level_ok),
            "preserves_original_behaviour": preserved,
        },
    )
    lines = [
        "# MerLin adaptation vs gate model (last-10 mean test accuracy, seeds 0-4, paired)",
        "",
        "| Comparison | Gate model | Class | MerLin | Class | Same |",
        "|---|---|---|---|---|---|",
    ]
    for row in rows:
        lines.append(
            f"| {row['comparison']} | {fmt_pair(row['gate'])} | {row['gate_class']} "
            f"| {fmt_pair(row['merlin'])} | {row['merlin_class']} | {'yes' if row['same_class'] else 'NO'} |"
        )
    lines += [
        "",
        "| Method | Noise | Gate mean | MerLin mean | MerLin - gate | within 0.05 |",
        "|---|---|---:|---:|---:|---|",
    ]
    for row in level_rows:
        noise = str(row["noise_db"])
        lines.append(
            f"| {row['method']} | {int(row['noise_db'])} dB | {gate_means[row['method']][noise]:.4f} "
            f"| {merlin_means[row['method']][noise]:.4f} | {row['difference']:+.4f} | {'yes' if row['within'] else 'NO'} |"
        )
    lines += [
        "",
        f"Verdict: the adaptation {'PRESERVES' if preserved else 'does NOT preserve'} the gate-model behaviour under the planned criteria "
        f"(same verdict classes: {sign_ok}; levels within {LEVEL_TOLERANCE}: {level_ok}).",
    ]
    (args.out / "merlin_vs_gate.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )

    figure, axis = plt.subplots(figsize=(6.4, 3.8))
    for method, color in METHOD_COLORS.items():
        axis.plot(
            NOISE_LEVELS,
            [gate_means[method][str(n)] for n in NOISE_LEVELS],
            "-o",
            color=color,
            label=f"{METHOD_LABELS[method]} (gate model)",
        )
        axis.plot(
            NOISE_LEVELS,
            [merlin_means[method][str(n)] for n in NOISE_LEVELS],
            "--s",
            color=color,
            label=f"{METHOD_LABELS[method]} (MerLin adaptation)",
        )
    axis.set_xticks(NOISE_LEVELS)
    axis.set_xlabel("noise power (dB)")
    axis.set_ylabel("test accuracy (last-10-round mean)")
    axis.set_ylim(0, 1)
    axis.grid(True, color="#e5e5e5", lw=0.6)
    for spine in ("top", "right"):
        axis.spines[spine].set_visible(False)
    axis.legend(fontsize=7, frameon=False, ncol=2, loc="upper center")
    axis.set_title(
        "Gate model vs MerLin adaptation (simulated, mean over 5 seeds)", fontsize=9
    )
    figure.tight_layout()
    for suffix in ("png", "pdf"):
        figure.savefig(args.out / f"fig_merlin_vs_gate.{suffix}", dpi=160)
        figure.savefig(
            args.sweeps_dir / "merlin_e1" / f"fig_merlin_vs_gate.{suffix}", dpi=160
        )
    plt.close(figure)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
