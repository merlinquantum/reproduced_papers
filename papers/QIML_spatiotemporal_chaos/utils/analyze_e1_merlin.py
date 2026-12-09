"""Apply the Phase 4 Adaptation Plan analysis (LOG.md) to the photonic-prior runs.

Compares arm A1P (MerLin photonic Born machine prior) with the Phase 3 sweeps:

* prior fit: JS divergence to the test histogram, per seed, against the same
  seed's QCBM prior and the plan's tolerance (``<= 2 x`` the QCBM value);
* forecast: paired differences by seed against the S1 arms with the S1
  separation rule (``analyze_e1_sweep.paired_comparison``);
* DP3 (paper-text loss, one seed) next to the S2 runs D3 and D4.

A1P runs are collected from one or more sweep directories, because seed 2 was
rerun in its own sweep after an interruption. Only runs whose ``run_status.json``
says ``COMPLETED`` are used; every other attempt is listed as excluded.

Writes ``<out>/e1_merlin_summary.json`` and ``<out>/e1_merlin_table.md``.

Usage::

    python utils/analyze_e1_merlin.py --s1-dir outdir/sweeps/e1_main_<ts> \
        --s2-dir outdir/sweeps/e1_gap_diag_<ts> \
        --merlin-dir outdir/sweeps/e1_merlin_<ts> \
        --merlin-dir outdir/sweeps/e1_merlin_seed2_<ts> \
        --merlin-diag-dir outdir/sweeps/e1_merlin_diag_<ts> --out results
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from analyze_e1_sweep import (
    PRIMARY_METRIC,
    SECONDARY_METRICS,
    arm_values,
    load_runs,
    paired_comparison,
)

PHOTONIC_ARM = "A1P_photonic"
QCBM_ARM = "A1_qcbm"
REFERENCE_ARMS = ["A1_qcbm", "A0_none", "A2_empirical", "A5_uniform"]
PLANNED_SEEDS = (0, 1, 2)
PRIOR_JS_TOLERANCE_FACTOR = 2.0
DIAG_LABELS = {
    "DP3_A1P_fixed_l1e4": "DP3: photonic prior",
    "D3_A1_fixed_l1e4": "D3: QCBM prior",
    "D4_A2_fixed_l1e4": "D4: exact histogram",
}


def collect_photonic_runs(sweep_dirs: list[Path]) -> tuple[dict[int, dict], list[dict]]:
    """Return ``{seed: run_record}`` for COMPLETED A1P runs and the excluded attempts.

    Raises
    ------
    ValueError
        If a seed has two completed runs, a planned seed has none, or the
        primary metric is not finite.
    """
    completed: dict[int, dict] = {}
    excluded: list[dict] = []
    for sweep_dir in sweep_dirs:
        for status_path in sorted(
            sweep_dir.glob(f"{PHOTONIC_ARM}/seed*/run_*/run_status.json")
        ):
            run_status = json.loads(status_path.read_text())
            run_dir = status_path.parent
            seed = int(run_status["seed"])
            if run_status["status"] != "COMPLETED":
                excluded.append(
                    {
                        "run_dir": str(run_dir),
                        "seed": seed,
                        "status": run_status["status"],
                    }
                )
                continue
            if seed in completed:
                raise ValueError(f"Two completed A1P runs for seed {seed}")
            metrics = json.loads((run_dir / "metrics.json").read_text())
            if not math.isfinite(metrics["evaluation"]["test"][PRIMARY_METRIC]["mean"]):
                raise ValueError(f"Non-finite primary metric in {run_dir}")
            completed[seed] = {
                "run_dir": str(run_dir),
                "metrics": metrics,
                "code": run_status["code"],
                "started_at": run_status["started_at"],
                "completed_at": run_status["completed_at"],
            }
    if tuple(sorted(completed)) != PLANNED_SEEDS:
        raise ValueError(
            f"A1P coverage {sorted(completed)} differs from plan {PLANNED_SEEDS}"
        )
    return completed, excluded


def single_run(sweep_dir: Path, label: str) -> dict:
    """Metrics of the one completed seed-0 run of ``label`` in a diagnostic sweep."""
    (status_path,) = sweep_dir.glob(f"{label}/seed0/run_*/run_status.json")
    run_status = json.loads(status_path.read_text())
    if run_status["status"] != "COMPLETED":
        raise ValueError(f"{label} is {run_status['status']}")
    metrics = json.loads((status_path.parent / "metrics.json").read_text())
    return {
        "run_dir": str(status_path.parent),
        "test": {
            metric: float(metrics["evaluation"]["test"][metric]["mean"])
            for metric in [PRIMARY_METRIC, "spectrum_log_mse"]
        },
        "n_diverged": metrics["evaluation"]["test"]["n_diverged"],
        "prior_vs_test_hist_js": metrics["prior"]["vs_test_histogram"]["js_divergence"],
        "train_seconds": metrics["training"]["train_seconds"],
    }


def summarize(s1_runs: dict, photonic: dict[int, dict], excluded: list[dict]) -> dict:
    """Prior-fit check, per-metric seed values and paired comparisons for A1P."""
    runs = dict(s1_runs)
    runs[PHOTONIC_ARM] = photonic
    prior_fit = []
    for seed in PLANNED_SEEDS:
        photonic_js = photonic[seed]["metrics"]["prior"]["vs_test_histogram"][
            "js_divergence"
        ]
        qcbm_js = s1_runs[QCBM_ARM][seed]["metrics"]["prior"]["vs_test_histogram"][
            "js_divergence"
        ]
        prior_fit.append(
            {
                "seed": seed,
                "photonic_js_test": photonic_js,
                "qcbm_js_test": qcbm_js,
                "ratio": photonic_js / qcbm_js,
                "within_tolerance": photonic_js <= PRIOR_JS_TOLERANCE_FACTOR * qcbm_js,
            }
        )
    metrics = {}
    for metric in [PRIMARY_METRIC, *SECONDARY_METRICS]:
        photonic_values = arm_values(runs, PHOTONIC_ARM, metric)
        metrics[metric] = {
            "values": {
                arm: arm_values(runs, arm, metric)
                for arm in [PHOTONIC_ARM, *REFERENCE_ARMS]
            },
            "paired": {
                f"{PHOTONIC_ARM} - {arm}": paired_comparison(
                    photonic_values, arm_values(runs, arm, metric)
                )
                for arm in REFERENCE_ARMS
            },
        }
    first = photonic[PLANNED_SEEDS[0]]["metrics"]
    return {
        "prior_fit": prior_fit,
        "prior_fit_within_tolerance": all(row["within_tolerance"] for row in prior_fit),
        "metrics": metrics,
        "hardware": first["prior"]["fit"]["photonic"],
        "prior_trainable_params": first["prior"]["trainable_params"],
        "train_seconds": {
            seed: photonic[seed]["metrics"]["training"]["train_seconds"]
            for seed in PLANNED_SEEDS
        },
        "runs": {
            seed: {
                key: photonic[seed][key]
                for key in ("run_dir", "code", "started_at", "completed_at")
            }
            for seed in PLANNED_SEEDS
        },
        "excluded_attempts": excluded,
    }


def to_markdown(summary: dict, diagnostics: dict) -> str:
    """Render the summary as Markdown tables."""
    lines = [
        "# E1 photonic prior (MerLin adaptation), reduced scope",
        "",
        "## Prior fit: JS divergence to the test histogram",
        "",
        "| Seed | Photonic | QCBM | Ratio | Within 2x tolerance |",
        "|---|---|---|---|---|",
    ]
    for row in summary["prior_fit"]:
        lines.append(
            f"| {row['seed']} | {row['photonic_js_test']:.4f} | {row['qcbm_js_test']:.4f} "
            f"| {row['ratio']:.2f} | {'yes' if row['within_tolerance'] else 'no'} |"
        )
    for metric, block in summary["metrics"].items():
        lines += [
            "",
            f"## Test `{metric}`: seed values",
            "",
            "| Arm | seed 0 | seed 1 | seed 2 | mean | sd |",
            "|---|---|---|---|---|---|",
        ]
        for arm, values in block["values"].items():
            array = np.array([values[seed] for seed in PLANNED_SEEDS])
            cells = " | ".join(f"{value:.4g}" for value in array)
            lines.append(
                f"| {arm} | {cells} | {array.mean():.4g} | {array.std(ddof=1):.4g} |"
            )
        lines += [
            "",
            "| Paired difference | mean | sd | same sign | verdict |",
            "|---|---|---|---|---|",
        ]
        for name, paired in block["paired"].items():
            lines.append(
                f"| {name} | {paired['mean_difference']:.4g} | {paired['sd_difference']:.4g} "
                f"| {'yes' if paired['same_sign'] else 'no'} | {paired['verdict']} |"
            )
    lines += [
        "",
        "## Paper-text loss, prior weight 1e4, seed 0 (preliminary)",
        "",
        f"| Run | Test `{PRIMARY_METRIC}` | Test `spectrum_log_mse` | Diverged rollouts | Prior JS to test histogram |",
        "|---|---|---|---|---|",
    ]
    for label, record in diagnostics.items():
        lines.append(
            f"| {DIAG_LABELS[label]} | {record['test'][PRIMARY_METRIC]:.4g} "
            f"| {record['test']['spectrum_log_mse']:.4g} | {record['n_diverged']} "
            f"| {record['prior_vs_test_hist_js']:.4g} |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--s1-dir", type=Path, required=True)
    parser.add_argument("--s2-dir", type=Path, required=True)
    parser.add_argument("--merlin-dir", type=Path, action="append", required=True)
    parser.add_argument("--merlin-diag-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="Output directory")
    args = parser.parse_args()

    photonic, excluded = collect_photonic_runs(args.merlin_dir)
    summary = summarize(load_runs(args.s1_dir), photonic, excluded)
    diagnostics = {
        "DP3_A1P_fixed_l1e4": single_run(args.merlin_diag_dir, "DP3_A1P_fixed_l1e4"),
        "D3_A1_fixed_l1e4": single_run(args.s2_dir, "D3_A1_fixed_l1e4"),
        "D4_A2_fixed_l1e4": single_run(args.s2_dir, "D4_A2_fixed_l1e4"),
    }
    summary["paper_text_loss_seed0"] = diagnostics
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "e1_merlin_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    table = to_markdown(summary, diagnostics)
    (args.out / "e1_merlin_table.md").write_text(table)
    print(table)


if __name__ == "__main__":
    main()
