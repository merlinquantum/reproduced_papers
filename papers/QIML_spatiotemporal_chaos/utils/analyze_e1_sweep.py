"""Apply the predeclared Sweep S1 analysis (LOG.md) to an E1 comparison sweep.

Reads ``sweep_status.json`` and every run's ``run_status.json`` / ``metrics.json``
from a sweep directory, checks coverage against the plan, and writes:

``<out>/e1_sweep_summary.json``
    Per-arm seed values, mean and sd, paper-style relative change vs A0, and
    the paired comparisons with their separation verdict.
``<out>/e1_sweep_table.md``
    The same numbers as Markdown tables.

Separation rule (fixed before launch): all paired differences share a sign and
``|mean paired difference| > 2 x sd of the paired differences``.

Usage::

    python utils/analyze_e1_sweep.py --sweep-dir outdir/sweeps/e1_main_<ts> \
        --out results
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

PRIMARY_METRIC = "mse_first_k"
SECONDARY_METRICS = [
    "spectrum_log_mse",
    "pdf_js",
    "pdf_w1",
    "tail_prob_abs_error",
    "autocorr_rel_error",
    "mse_full",
]
BASELINE = "A0_none"
PAIRED_COMPARISONS = [
    ("A1_qcbm", "A0_none"),
    ("A1_qcbm", "A2_empirical"),
    ("A1_qcbm", "A5_uniform"),
    ("A2_empirical", "A0_none"),
]


def load_runs(sweep_dir: Path) -> dict[str, dict[int, dict]]:
    """Return ``{candidate: {seed: run_record}}`` for COMPLETED runs, checking coverage.

    Raises
    ------
    ValueError
        If a planned run is missing, duplicated, not completed, or non-finite.
    """
    status = json.loads((sweep_dir / "sweep_status.json").read_text())
    runs: dict[str, dict[int, dict]] = {}
    for candidate in status["candidates"]:
        name = candidate["name"] if isinstance(candidate, dict) else candidate
        runs[name] = {}
    for entry in status["runs"]:
        if entry["status"] != "COMPLETED":
            raise ValueError(f"Run not completed: {entry}")
        run_dir = sweep_dir / entry["run_dir"]
        run_status = json.loads((run_dir / "run_status.json").read_text())
        if run_status["status"] != "COMPLETED":
            raise ValueError(f"run_status.json not COMPLETED in {run_dir}")
        metrics = json.loads((run_dir / "metrics.json").read_text())
        candidate, seed = entry["candidate"], int(entry["seed"])
        if seed in runs.setdefault(candidate, {}):
            raise ValueError(f"Duplicate run for {candidate} seed {seed}")
        value = metrics["evaluation"]["test"][PRIMARY_METRIC]["mean"]
        if not math.isfinite(value):
            raise ValueError(f"Non-finite primary metric in {run_dir}")
        runs[candidate][seed] = {
            "run_dir": entry["run_dir"],
            "metrics": metrics,
            "code": run_status.get("code"),
        }
    expected = int(status["expected_runs"])
    observed = sum(len(seeds) for seeds in runs.values())
    if observed != expected:
        raise ValueError(f"Coverage mismatch: observed {observed}, planned {expected}")
    seed_sets = {tuple(sorted(seeds)) for seeds in runs.values()}
    if len(seed_sets) != 1:
        raise ValueError(f"Arms have different seed sets: {seed_sets}")
    return runs


def arm_values(runs: dict, candidate: str, metric: str, split: str = "test") -> dict:
    """Seed -> seed-level metric (mean over evaluation trajectories)."""
    return {
        seed: float(record["metrics"]["evaluation"][split][metric]["mean"])
        for seed, record in sorted(runs[candidate].items())
    }


def paired_comparison(values_a: dict, values_b: dict) -> dict:
    """Paired difference ``a - b`` by seed and the predeclared separation verdict."""
    seeds = sorted(values_a)
    differences = np.array([values_a[s] - values_b[s] for s in seeds])
    mean_diff = float(differences.mean())
    sd_diff = float(differences.std(ddof=1)) if len(differences) > 1 else float("nan")
    same_sign = bool(np.all(differences > 0) or np.all(differences < 0))
    separated = same_sign and abs(mean_diff) > 2.0 * sd_diff
    if separated:
        verdict = "lower (better)" if mean_diff < 0 else "higher (worse)"
        verdict = f"separation: first arm {verdict}"
    else:
        verdict = "no clear separation"
    return {
        "differences": differences.tolist(),
        "mean_difference": mean_diff,
        "sd_difference": sd_diff,
        "same_sign": same_sign,
        "separated": separated,
        "verdict": verdict,
    }


def training_diagnostics(runs: dict, candidate: str) -> dict:
    """Prior-term share of the final-epoch loss, best val MSE, wall-clock, prior fit."""
    shares, best_val, seconds, prior_js = [], [], [], []
    for record in runs[candidate].values():
        training = record["metrics"]["training"]
        last = training["history"][-1]
        loss_cfg = record["metrics"]["loss"]
        prior_part = (
            loss_cfg["lambda_kl"] * last["kl"]
            + loss_cfg["lambda_mmd"] * last["mmd"]
            + loss_cfg["lambda_peak"] * last["peak"]
        )
        shares.append(prior_part / last["total"] if last["total"] else float("nan"))
        best_val.append(training["best_val_one_step_mse"])
        seconds.append(training["train_seconds"])
        vs_test = record["metrics"]["prior"]["vs_test_histogram"]
        prior_js.append(vs_test["js_divergence"] if vs_test else float("nan"))
    prior = next(iter(runs[candidate].values()))["metrics"]["prior"]
    return {
        "prior_loss_share_final_epoch": shares,
        "best_val_one_step_mse": best_val,
        "train_seconds": seconds,
        "prior_vs_test_hist_js": prior_js,
        "prior_trainable_params": prior["trainable_params"],
        "model_params": next(iter(runs[candidate].values()))["metrics"]["model_params"],
    }


def summarize(runs: dict) -> dict:
    """Build the full predeclared-analysis summary."""
    metrics = [PRIMARY_METRIC, *SECONDARY_METRICS]
    arms = {}
    for candidate in runs:
        arm = {"seeds": sorted(runs[candidate]), "metrics": {}}
        for metric in metrics:
            values = arm_values(runs, candidate, metric)
            array = np.array(list(values.values()))
            arm["metrics"][metric] = {
                "values": array.tolist(),
                "mean": float(array.mean()),
                "sd": float(array.std(ddof=1)),
            }
        baseline = arm_values(runs, BASELINE, PRIMARY_METRIC)
        own = arm_values(runs, candidate, PRIMARY_METRIC)
        relative = np.array([100.0 * (baseline[s] - own[s]) / baseline[s] for s in own])
        arm["relative_change_vs_A0_pct"] = {
            "values": relative.tolist(),
            "mean": float(relative.mean()),
            "sd": float(relative.std(ddof=1)),
        }
        arm["n_diverged_test"] = [
            int(r["metrics"]["evaluation"]["test"]["n_diverged"])
            for r in runs[candidate].values()
        ]
        arm["training"] = training_diagnostics(runs, candidate)
        arms[candidate] = arm

    comparisons = []
    for first, second in PAIRED_COMPARISONS:
        if first not in runs or second not in runs:
            continue
        row = {"first": first, "second": second, "metrics": {}}
        for metric in metrics:
            row["metrics"][metric] = paired_comparison(
                arm_values(runs, first, metric), arm_values(runs, second, metric)
            )
        comparisons.append(row)
    code_states = {
        json.dumps(r["code"], sort_keys=True) for c in runs.values() for r in c.values()
    }
    return {
        "coverage": "COMPLETE SWEEP",
        "primary_metric": f"test.{PRIMARY_METRIC}",
        "separation_rule": "all paired differences same sign and |mean| > 2 x sd",
        "n_code_states": len(code_states),
        "arms": arms,
        "paired_comparisons": comparisons,
    }


def to_markdown(summary: dict) -> str:
    """Render the summary as Markdown tables."""
    metrics = [PRIMARY_METRIC, *SECONDARY_METRICS]
    lines = [
        "Arm metrics (test split, seed-level value = mean over 30 test trajectories;"
        " mean ± sd over 3 seeds)",
        "",
        "| Arm | " + " | ".join(metrics) + " | Δ vs A0 (%) | diverged |",
        "|---" * (len(metrics) + 3) + "|",
    ]
    for name, arm in summary["arms"].items():
        cells = [
            f"{arm['metrics'][m]['mean']:.4g} ± {arm['metrics'][m]['sd']:.2g}"
            for m in metrics
        ]
        rel = arm["relative_change_vs_A0_pct"]
        lines.append(
            f"| {name} | "
            + " | ".join(cells)
            + f" | {rel['mean']:+.1f} ± {rel['sd']:.1f} | {sum(arm['n_diverged_test'])} |"
        )
    lines += [
        "",
        "Training diagnostics (per seed)",
        "",
        "| Arm | best val one-step MSE | prior share of final loss | train s | prior JS vs test hist | prior params |",
        "|---|---|---|---|---|---|",
    ]
    for name, arm in summary["arms"].items():
        t = arm["training"]
        lines.append(
            f"| {name} | "
            + ", ".join(f"{v:.5f}" for v in t["best_val_one_step_mse"])
            + " | "
            + ", ".join(f"{v:.2e}" for v in t["prior_loss_share_final_epoch"])
            + " | "
            + ", ".join(f"{v:.0f}" for v in t["train_seconds"])
            + " | "
            + ", ".join(f"{v:.4f}" for v in t["prior_vs_test_hist_js"])
            + f" | {t['prior_trainable_params']} |"
        )
    lines += [
        "",
        "Paired comparisons (difference = first − second, per seed; lower is better)",
        "",
        "| Comparison | Metric | per-seed differences | mean | sd | verdict |",
        "|---|---|---|---|---|---|",
    ]
    for row in summary["paired_comparisons"]:
        for metric in metrics:
            c = row["metrics"][metric]
            lines.append(
                f"| {row['first']} − {row['second']} | {metric} | "
                + ", ".join(f"{d:+.4g}" for d in c["differences"])
                + f" | {c['mean_difference']:+.4g} | {c['sd_difference']:.3g} | {c['verdict']} |"
            )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sweep-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="Output directory")
    args = parser.parse_args()
    runs = load_runs(args.sweep_dir)
    summary = summarize(runs)
    summary["sweep_dir"] = args.sweep_dir.name
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "e1_sweep_summary.json").write_text(json.dumps(summary, indent=2))
    markdown = to_markdown(summary)
    (args.out / "e1_sweep_table.md").write_text(markdown)
    print(markdown)


if __name__ == "__main__":
    main()
