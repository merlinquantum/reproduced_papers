"""Phase 5 fair comparison: tuned baselines vs the paper-lr results (Phase 5 comparison plan, frozen before the runs).

Usage (repository root)::

    .venv/bin/python papers/slimqfl_pole_angle/utils/compare_fair_baselines.py \
        --sweeps-dir papers/slimqfl_pole_angle/outdir/sweeps \
        --out papers/slimqfl_pole_angle/results

Reads the four lr-tuning sweeps (validation split, ideal channel), the tuned
confirmation sweep ``p5_tuned_e1`` (test split, Rayleigh channel at -40 and
-20 dB), ``e1_main`` (every method at the paper's lr 0.01) and ``merlin_e1``
(MerLin adaptation at lr 0.01). Every value comes from ``metrics.json`` at full
precision. Writes ``fair_comparison.{json,md}`` and ``fig_fair_comparison.{png,pdf}``
to ``--out`` and to the ``p5_tuned_e1`` sweep directory.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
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

from lib.analysis import load_plan, paired_comparison, select_candidate  # noqa: E402
from lib.experiment_logging import write_json  # noqa: E402
from report_results import (  # noqa: E402
    PAPER_FIG6,
    collect,
    find,
    fmt_pair,
    metric_by_seed,
    stats_row,
)

NOISE = (-40.0, -20.0)
TIE_GAP = 0.03
# Tuning sweep -> methods that use its selected lr (Phase 5 plan, stage C).
TUNING_FAMILIES = {
    "tune_slimqfl": ("slimqfl", "slimqfl_pole"),
    "tune_vanilla_qfl": ("vanilla_qfl",),
    "tune_classical_fl": ("classical_fl", "classical_slimfl"),
    "tune_logistic_fl": ("logistic_fl",),
}
SYSTEMS = {
    "slimqfl": ("SlimQFL", "paper method (QSNN)"),
    "vanilla_qfl": ("Vanilla QFL", "paper baseline (QSNN)"),
    "slimqfl_pole": ("SlimQFL-Pole", "paper baseline (QSNN)"),
    "classical_fl": ("Classical FL, MLP 16-3-4", "additional fair baseline"),
    "classical_slimfl": (
        "Classical SlimFL, MLP 16-3-4",
        "additional control (C1 mechanism)",
    ),
    "logistic_fl": ("Logistic regression FL", "additional fair baseline"),
}
PAPER_NAMES = {
    "slimqfl": "SlimQFL (paper)",
    "vanilla_qfl": "Vanilla QFL (paper)",
    "slimqfl_pole": "SlimQFL-Pole (paper)",
    "classical_fl": "Classical FL (paper; architecture not stated)",
}
COLORS = {
    "slimqfl": "#257de0",
    "vanilla_qfl": "#f47230",
    "slimqfl_pole": "#00b894",
    "classical_fl": "#8c6bd6",
    "classical_slimfl": "#c9477a",
    "logistic_fl": "#6b6b6b",
}


def _complete_summary(sweeps_dir: Path, sweep_id: str) -> dict:
    summary = json.loads((sweeps_dir / sweep_id / "summary.json").read_text())
    if summary["verdict"] != "COMPLETE SWEEP":
        raise ValueError(f"{sweep_id} is {summary['verdict']}")
    return summary


def tuning_selection(sweeps_dir: Path, sweep_id: str) -> dict:
    """Selected lr and per-lr validation table of one tuning family.

    When the 4-value grid selects lr 0.1, the plan's predeclared follow-up sweep
    ``<sweep_id>_lr03`` (lr 0.3) must exist; the same rule (tuning plan,
    ``select_candidate``) is then applied over all five values.
    """
    summary = _complete_summary(sweeps_dir, sweep_id)
    selection = summary["selection"]
    all_rows = list(summary["rows"])
    if float(selection["selected_candidate"]["training.lr"]) == 0.1:
        follow_up = _complete_summary(sweeps_dir, f"{sweep_id}_lr03")
        all_rows += follow_up["rows"]
        plan = load_plan(PROJECT_DIR / "utils" / "sweep_plans" / f"{sweep_id}.json")
        selection = select_candidate(plan, all_rows, "COMPLETE SWEEP")
    selected_lr = float(selection["selected_candidate"]["training.lr"])
    summary = {"rows": all_rows, "selection": selection}
    rows = [
        {
            "lr": float(row["candidate"]["training.lr"]),
            "validation_mean": row["metric_mean"],
            "validation_std": row["metric_std"],
            "test_mean": row["last10_test_mean"],
            "runs": f"{row['successful_runs']}/{row['expected_runs']}",
        }
        for row in summary["rows"]
    ]
    return {
        "selected_lr": selected_lr,
        "tied": summary["selection"]["tied_labels"],
        "rows": sorted(rows, key=lambda row: row["lr"]),
    }


def wall_clock_by_method(sweeps_dir: Path, sweep_id: str) -> dict[str, float]:
    """Mean wall-clock seconds per run, by method, from ``sweep_status.json``."""
    status = json.loads((sweeps_dir / sweep_id / "sweep_status.json").read_text())
    seconds: dict[str, list[float]] = {}
    for run in status["runs"]:
        snapshot = json.loads(
            (
                sweeps_dir / sweep_id / run["run_dir"] / "config_snapshot.json"
            ).read_text()
        )
        elapsed = datetime.fromisoformat(run["completed_at"]) - datetime.fromisoformat(
            run["started_at"]
        )
        seconds.setdefault(snapshot["federated"]["method"], []).append(
            elapsed.total_seconds()
        )
    return {method: float(np.mean(values)) for method, values in seconds.items()}


def classify(pair: dict) -> str:
    """Tie / positive / negative / inconclusive (Phase 1 rule)."""
    low, high, mean = pair["ci95_low"], pair["ci95_high"], pair["mean_difference"]
    if low <= 0 <= high:
        return "tie" if abs(mean) < TIE_GAP else "inconclusive"
    return "positive" if low > 0 else "negative"


def per_seed(groups: dict, method: str, noise: float) -> dict[int, float]:
    """Per-seed last-10 test accuracy of one method at one noise level."""
    found = find(groups, method, noise=noise)
    if found is None:
        raise KeyError(f"No runs for {method} at {noise} dB")
    return metric_by_seed(found)


def drop(groups: dict, method: str) -> dict[int, float]:
    """Per-seed accuracy change from -40 to -20 dB."""
    good, poor = per_seed(groups, method, -40.0), per_seed(groups, method, -20.0)
    return {seed: poor[seed] - good[seed] for seed in good}


def claim_comparisons(groups: dict) -> dict:
    """Predeclared paired comparisons for one result set (A minus B)."""
    out = {}
    for noise in NOISE:
        tag = f"{int(noise)} dB"
        for a, b in (
            ("slimqfl", "vanilla_qfl"),
            ("slimqfl", "slimqfl_pole"),
            ("slimqfl", "classical_fl"),
            ("slimqfl", "logistic_fl"),
            ("vanilla_qfl", "logistic_fl"),
        ):
            out[f"{a} - {b} @ {tag}"] = paired_comparison(
                per_seed(groups, a, noise), per_seed(groups, b, noise)
            )
    quantum_margin = {
        seed: value - drop(groups, "vanilla_qfl")[seed]
        for seed, value in drop(groups, "slimqfl").items()
    }
    classical_margin = {
        seed: value - drop(groups, "classical_fl")[seed]
        for seed, value in drop(groups, "classical_slimfl").items()
    }
    out["robustness margin: (SlimQFL - Vanilla) drop"] = paired_comparison(
        quantum_margin, dict.fromkeys(quantum_margin, 0.0)
    )
    out["robustness margin: quantum slimming - classical slimming"] = paired_comparison(
        quantum_margin, classical_margin
    )
    return out


def c1_rule(comparisons: dict) -> str:
    """Phase 1 C1/C2 rule at the primary threshold (u_whole 8, Algorithm 2)."""
    poor = comparisons["slimqfl - vanilla_qfl @ -20 dB"]
    good = comparisons["slimqfl - vanilla_qfl @ -40 dB"]
    positive = (
        poor["positive_seeds"] >= 4
        and poor["t_pvalue"] < 0.05
        and poor["mean_difference"] > 0
    )
    if positive and classify(good) == "tie":
        return "criterion met at the primary threshold"
    return "criterion not met at the primary threshold"


def main() -> int:
    """Write the Phase 5 comparison artifacts."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sweeps-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    selections = {
        sid: tuning_selection(args.sweeps_dir, sid) for sid in TUNING_FAMILIES
    }
    selected_lr = {
        method: selections[sid]["selected_lr"]
        for sid, methods in TUNING_FAMILIES.items()
        for method in methods
    }
    sweeps = {
        name: collect(args.sweeps_dir / name)
        for name in ("p5_tuned_e1", "e1_main", "merlin_e1")
    }
    for name, sweep in sweeps.items():
        if sweep["status"] != "COMPLETED":
            raise ValueError(f"Sweep {name} is {sweep['status']}, not COMPLETED")
    tuned, paper_lr = sweeps["p5_tuned_e1"]["groups"], sweeps["e1_main"]["groups"]
    for method, lr in selected_lr.items():
        for noise in NOISE:
            for seed, metrics in find(tuned, method, noise=noise).items():
                if float(metrics["lr"]) != lr:
                    raise ValueError(
                        f"{method} seed {seed} ran with lr {metrics['lr']}, selected {lr}"
                    )
    wall_tuned = wall_clock_by_method(args.sweeps_dir, "p5_tuned_e1")
    wall_merlin = wall_clock_by_method(args.sweeps_dir, "merlin_e1")

    systems = []
    for method, (name, role) in SYSTEMS.items():
        for label, groups, lr in (
            ("tuned", tuned, selected_lr[method]),
            ("lr 0.01", paper_lr, 0.01),
        ):
            stats = {str(n): stats_row(find(groups, method, noise=n)) for n in NOISE}
            any_seed = next(iter(find(groups, method, noise=-40.0).values()))
            systems.append(
                {
                    "method": method,
                    "system": name,
                    "role": role,
                    "provenance": "local",
                    "setting": label,
                    "lr": lr,
                    "scope": "paper-accurate (inferred protocol), simulated",
                    "runs": f"{sum(s['n'] for s in stats.values())}/{2 * 5}",
                    "stats": stats,
                    "parameters": int(any_seed["trainable_parameters"]),
                    "wall_clock_s": wall_tuned[method] if label == "tuned" else None,
                    "status": "COMMENSURABLE",
                }
            )
    for method in ("slimqfl", "vanilla_qfl", "slimqfl_pole"):
        stats = {
            str(n): stats_row(find(sweeps["merlin_e1"]["groups"], method, noise=n))
            for n in NOISE
        }
        any_seed = next(
            iter(find(sweeps["merlin_e1"]["groups"], method, noise=-40.0).values())
        )
        systems.append(
            {
                "method": method,
                "system": f"{SYSTEMS[method][0]} (MerLin adaptation)",
                "role": "photonic adaptation (Phase 4)",
                "provenance": "local",
                "setting": "lr 0.01",
                "lr": 0.01,
                "scope": "reduced-scope validation, simulated",
                "runs": f"{sum(s['n'] for s in stats.values())}/{2 * 5}",
                "stats": stats,
                "parameters": int(any_seed["trainable_parameters"]),
                "wall_clock_s": wall_merlin[method],
                "status": "COMMENSURABLE with lr 0.01 results; PARTIALLY_COMMENSURABLE with tuned results (unequal tuning budget)",
            }
        )

    comparisons = {
        "tuned": claim_comparisons(tuned),
        "lr 0.01": claim_comparisons(paper_lr),
    }
    verdicts = {setting: c1_rule(rows) for setting, rows in comparisons.items()}
    write_json(
        args.out / "fair_comparison.json",
        {
            "tuning": selections,
            "selected_lr": selected_lr,
            "systems": systems,
            "comparisons": comparisons,
            "comparison_classes": {
                setting: {key: classify(pair) for key, pair in rows.items()}
                for setting, rows in comparisons.items()
            },
            "c1_c2_rule": verdicts,
            "paper_fig6": {
                m: {str(k): v for k, v in vals.items()}
                for m, vals in PAPER_FIG6.items()
            },
        },
    )

    def cell(stats: dict, noise: float) -> str:
        row = stats[str(noise)]
        return f"{100 * row['mean']:.1f} +- {100 * row['std']:.1f}"

    lines = [
        "# Phase 5 fair comparison (last-10 mean test accuracy, %, seeds 0-4, mean +- std)",
        "",
        "## Learning-rate tuning (validation split, ideal channel, seeds 0-2)",
        "",
        "| Tuning sweep | lr | validation mean | validation std | test mean (info only) | runs |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for sid, selection in selections.items():
        for row in selection["rows"]:
            mark = " **selected**" if row["lr"] == selection["selected_lr"] else ""
            lines.append(
                f"| {sid} | {row['lr']}{mark} | {100 * row['validation_mean']:.2f} | {100 * row['validation_std']:.2f} "
                f"| {100 * row['test_mean']:.2f} | {row['runs']} |"
            )
    lines += [
        "",
        "## Systems",
        "",
        "| System | Role | Provenance | Scope | Setting (lr) | Runs | -40 dB | -20 dB | Params | Wall-clock / run (s) | Status |",
        "|---|---|---|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for method, values in PAPER_FIG6.items():
        lines.append(
            f"| {PAPER_NAMES[method]} | paper-reported | paper-reported (Fig. 6, digitised +-3) | paper | 0.01 | n/a "
            f"| {100 * values[-40.0]:.0f} | {100 * values[-20.0]:.0f} | {'56' if method == 'classical_fl' else 'n/a'} | n/a | reference only |"
        )
    for row in systems:
        wall = "n/a" if row["wall_clock_s"] is None else f"{row['wall_clock_s']:.0f}"
        lines.append(
            f"| {row['system']} | {row['role']} | {row['provenance']} | {row['scope']} | {row['setting']} ({row['lr']}) "
            f"| {row['runs']} | {cell(row['stats'], -40.0)} | {cell(row['stats'], -20.0)} | {row['parameters']} | {wall} | {row['status']} |"
        )
    for setting, rows in comparisons.items():
        lines += [
            "",
            f"## Paired comparisons, {setting} (pp; 95 % CI; t and Wilcoxon p)",
            "",
        ]
        lines += ["| Comparison | Difference | Class |", "|---|---|---|"]
        for key, pair in rows.items():
            lines.append(f"| {key} | {fmt_pair(pair)} | {classify(pair)} |")
        lines += ["", f"C1/C2 Phase 1 rule ({setting}): {verdicts[setting]}."]
    (args.out / "fair_comparison.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )

    figure, axes = plt.subplots(1, 2, figsize=(9.6, 3.9), sharey=True)
    offsets = np.linspace(-0.3, 0.3, len(SYSTEMS))
    for axis, noise in zip(axes, NOISE):
        for offset, (method, (name, _role)) in zip(offsets, SYSTEMS.items()):
            for row in systems:
                if row["method"] != method or "MerLin" in row["system"]:
                    continue
                stats = row["stats"][str(noise)]
                tuned_row = row["setting"] == "tuned"
                axis.errorbar(
                    (0 if tuned_row else 1) + offset,
                    stats["mean"],
                    yerr=stats["std"],
                    fmt="o",
                    ms=7,
                    color=COLORS[method],
                    mfc=COLORS[method] if tuned_row else "white",
                    capsize=2,
                    label=name if tuned_row else None,
                )
            if method in PAPER_FIG6:
                axis.plot(
                    2 + offset,
                    PAPER_FIG6[method][noise],
                    "x",
                    ms=8,
                    color=COLORS[method],
                )
        for row in systems:
            if "MerLin" in row["system"]:
                stats = row["stats"][str(noise)]
                axis.errorbar(
                    3 + offsets[list(SYSTEMS).index(row["method"])],
                    stats["mean"],
                    yerr=stats["std"],
                    fmt="s",
                    ms=7,
                    color=COLORS[row["method"]],
                    mfc="white",
                    capsize=2,
                )
        axis.set_xticks(
            [0, 1, 2, 3],
            [
                "tuned lr\n(local)",
                "lr 0.01\n(local)",
                "paper\n(reported)",
                "MerLin adapt.\nlr 0.01",
            ],
            fontsize=8,
        )
        axis.set_title(f"noise power {int(noise)} dB", fontsize=9)
        axis.axhline(0.25, color="#bbbbbb", lw=0.8, ls=":")
        axis.grid(True, axis="y", color="#e5e5e5", lw=0.6)
        for spine in ("top", "right"):
            axis.spines[spine].set_visible(False)
    axes[0].set_ylabel("test accuracy (last-10-round mean)")
    axes[0].set_ylim(0, 1)
    axes[1].legend(fontsize=7, frameon=False, loc="lower right")
    figure.suptitle(
        "Fair comparison, mini-MNIST 4 classes: simulated, 5 seeds (mean +- std); "
        "classical baselines ~67-68 params, QSNN 40; dotted line = chance",
        fontsize=8.5,
    )
    figure.tight_layout()
    for suffix in ("png", "pdf"):
        figure.savefig(args.out / f"fig_fair_comparison.{suffix}", dpi=160)
        figure.savefig(
            args.sweeps_dir / "p5_tuned_e1" / f"fig_fair_comparison.{suffix}", dpi=160
        )
    plt.close(figure)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
