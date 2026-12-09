"""Generate the Phase 5 fair-comparison table for E1 (LOG.md, Phase 5 Comparison Plan).

Systems, all at the reduced E1 scope with seeds 0-2 paired by seed:

* A0 no prior (paper's baseline), A1 QCBM prior (paper's method), A2 exact
  histogram, A5 uniform prior: sweep S1;
* A1P photonic prior (MerLin adaptation): Phase 4 sweeps;
* A3 Gaussian-mixture prior with 240 parameters (fair classical generator):
  Phase 5 sweep.

Only runs whose ``run_status.json`` says ``COMPLETED`` are used; other attempts
are listed as excluded. Each arm must have exactly one completed run per
planned seed. Paired comparisons use the S1 separation rule.

Also reports the single-seed paper-text-loss runs (D3, DP3, D4, DG3) and the C5
storage arithmetic. Writes ``<out>/e1_fair_comparison.json`` and
``<out>/e1_fair_comparison.md``.

Usage::

    python utils/compare_e1_fair.py --sweep-dir outdir/sweeps/e1_main_<ts> \
        --sweep-dir outdir/sweeps/e1_merlin_<ts> --sweep-dir outdir/sweeps/e1_merlin_seed2_<ts> \
        --sweep-dir outdir/sweeps/e1_fair_gmm_<ts> \
        --diag-dir outdir/sweeps/e1_gap_diag_<ts> --diag-dir outdir/sweeps/e1_merlin_diag_<ts> \
        --diag-dir outdir/sweeps/e1_fair_gmm_diag_<ts> --out results
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from analyze_e1_sweep import PRIMARY_METRIC, paired_comparison

PLANNED_SEEDS = (0, 1, 2)
SPECTRUM_METRIC = "spectrum_log_mse"
FLOAT32_BYTES = 4

# label -> (display name, role, provenance)
ARMS = {
    "A0_none": ("A0 no prior", "paper's baseline", "reproduced, Phase 3 (S1)"),
    "A1_qcbm": ("A1 QCBM prior", "paper's method", "reproduced, Phase 3 (S1)"),
    "A1P_photonic": ("A1P photonic prior", "MerLin adaptation", "Phase 4"),
    "A2_empirical": (
        "A2 exact histogram",
        "fair control, 0 trainable params",
        "Phase 3 (S1)",
    ),
    "A3_gmm": ("A3 Gaussian mixture", "fair control, iso-parameter", "Phase 5"),
    "A5_uniform": ("A5 uniform", "negative control", "Phase 3 (S1)"),
}
# (first, second, claim, comparison status, note); differences are first - second.
PAIRS = [
    ("A1_qcbm", "A0_none", "C1", "COMMENSURABLE", ""),
    ("A1_qcbm", "A2_empirical", "C4", "COMMENSURABLE", ""),
    (
        "A1_qcbm",
        "A3_gmm",
        "C4",
        "COMMENSURABLE",
        "240 vs 240 trainable prior parameters",
    ),
    ("A1_qcbm", "A5_uniform", "C4", "COMMENSURABLE", ""),
    ("A3_gmm", "A0_none", "control", "COMMENSURABLE", ""),
    ("A2_empirical", "A0_none", "control", "COMMENSURABLE", ""),
    ("A1P_photonic", "A0_none", "MerLin", "COMMENSURABLE", ""),
    ("A1P_photonic", "A1_qcbm", "MerLin", "COMMENSURABLE", "156 vs 240 parameters"),
    ("A1P_photonic", "A2_empirical", "MerLin", "COMMENSURABLE", ""),
    (
        "A1P_photonic",
        "A3_gmm",
        "MerLin",
        "PARTIALLY_COMMENSURABLE",
        "156 vs 240 parameters: the classical generator has 54 % more",
    ),
]
DIAGNOSTIC_RUNS = {
    "D3_A1_fixed_l1e4": "D3: QCBM prior",
    "DP3_A1P_fixed_l1e4": "DP3: photonic prior (MerLin)",
    "DG3_A3_fixed_l1e4": "DG3: Gaussian mixture",
    "D4_A2_fixed_l1e4": "D4: exact histogram",
}
PAPER_REPORTED = {
    "field_mse_first_100_relative_gain_pct": "17.25 ± 5.25",
    "spectrum_relative_gain_pct": "29.36 ± 9.01",
    "note": "QCBM prior vs no prior, paper-reported, full budget, single unseeded run",
}


def collect_runs(
    sweep_dirs: list[Path], labels: list[str]
) -> tuple[dict[str, dict[int, dict]], list[dict]]:
    """Return ``{label: {seed: record}}`` of COMPLETED runs and the excluded attempts.

    Raises
    ------
    ValueError
        On a duplicate completed run or a non-finite primary metric.
    """
    runs: dict[str, dict[int, dict]] = {label: {} for label in labels}
    excluded: list[dict] = []
    for sweep_dir in sweep_dirs:
        for status_path in sorted(sweep_dir.glob("*/seed*/run_*/run_status.json")):
            label = status_path.parents[2].name
            if label not in runs:
                continue
            run_status = json.loads(status_path.read_text())
            run_dir = status_path.parent
            seed = int(run_status["seed"])
            if run_status["status"] != "COMPLETED":
                excluded.append(
                    {
                        "run_dir": str(run_dir),
                        "label": label,
                        "seed": seed,
                        "status": run_status["status"],
                    }
                )
                continue
            if seed in runs[label]:
                raise ValueError(f"Two completed runs for {label} seed {seed}")
            metrics = json.loads((run_dir / "metrics.json").read_text())
            if not math.isfinite(metrics["evaluation"]["test"][PRIMARY_METRIC]["mean"]):
                raise ValueError(f"Non-finite primary metric in {run_dir}")
            runs[label][seed] = {
                "run_dir": str(run_dir),
                "metrics": metrics,
                "code": run_status["code"],
            }
    return runs, excluded


def seed_values(records: dict[int, dict], metric: str) -> dict[int, float]:
    return {
        seed: float(record["metrics"]["evaluation"]["test"][metric]["mean"])
        for seed, record in sorted(records.items())
    }


def mean_sd(values: list[float]) -> dict:
    array = np.array(values, dtype=float)
    return {
        "values": array.tolist(),
        "mean": float(array.mean()),
        "sd": float(array.std(ddof=1)),
    }


def summarize_arm(label: str, records: dict[int, dict]) -> dict:
    """Coverage, metrics, prior fit and timing of one arm."""
    observed = tuple(sorted(records))
    complete = observed == PLANNED_SEEDS
    arm = {
        "name": ARMS[label][0],
        "role": ARMS[label][1],
        "provenance": ARMS[label][2],
        "scope": "partial, reduced-scope",
        "successful_runs": len(observed),
        "expected_runs": len(PLANNED_SEEDS),
        "status": "COMPLETE" if complete else "PARTIAL",
    }
    if not complete:
        return arm
    first = records[PLANNED_SEEDS[0]]["metrics"]
    prior_js = [
        record["metrics"]["prior"]["vs_test_histogram"]["js_divergence"]
        if record["metrics"]["prior"]["vs_test_histogram"]
        else float("nan")
        for record in records.values()
    ]
    arm.update(
        {
            PRIMARY_METRIC: mean_sd(
                list(seed_values(records, PRIMARY_METRIC).values())
            ),
            SPECTRUM_METRIC: mean_sd(
                list(seed_values(records, SPECTRUM_METRIC).values())
            ),
            "prior_js_test": mean_sd(prior_js),
            "prior_trainable_params": first["prior"]["trainable_params"],
            "prior_stored_numbers": first["prior"]["stored_numbers"],
            "forecaster_params": first["model_params"],
            "train_seconds": [
                record["metrics"]["training"]["train_seconds"]
                for record in records.values()
            ],
            "run_dirs": [record["run_dir"] for record in records.values()],
        }
    )
    return arm


def storage_table(arms: dict, runs: dict) -> dict:
    """C5 arithmetic: float32 bytes of each prior representation and of the raw training data."""
    record = next(iter(runs["A2_empirical"].values()))
    metrics = record["metrics"]
    config = json.loads((Path(record["run_dir"]) / "config_snapshot.json").read_text())
    n_train = metrics["dataset"]["splits"]["train"]
    n_space = metrics["dataset"]["source_shape"][2]
    # The prior is fitted on train_window + 1 snapshots per training trajectory.
    raw_numbers = n_train * (int(config["dataset"]["train_window"]) + 1) * n_space
    raw_bytes = raw_numbers * FLOAT32_BYTES
    rows = {}
    for label in ("A1_qcbm", "A1P_photonic", "A3_gmm", "A2_empirical"):
        if arms[label]["status"] != "COMPLETE":
            continue
        numbers = arms[label]["prior_stored_numbers"]
        rows[label] = {
            "stored_numbers": numbers,
            "bytes": numbers * FLOAT32_BYTES,
            "ratio_raw_data_to_prior": raw_bytes / (numbers * FLOAT32_BYTES),
        }
    histogram_bytes = rows["A2_empirical"]["bytes"]
    for row in rows.values():
        row["ratio_histogram_to_prior"] = histogram_bytes / row["bytes"]
    return {
        "raw_training_numbers": raw_numbers,
        "raw_training_bytes": raw_bytes,
        "priors": rows,
    }


def diagnostic_runs(diag_dirs: list[Path]) -> dict:
    """Single-seed paper-text-loss runs, keyed by label."""
    runs, _ = collect_runs(diag_dirs, list(DIAGNOSTIC_RUNS))
    table = {}
    for label, records in runs.items():
        if list(records) != [0]:
            table[label] = {"status": "EVIDENCE_MISSING"}
            continue
        metrics = records[0]["metrics"]
        table[label] = {
            "status": "COMPLETED",
            "run_dir": records[0]["run_dir"],
            PRIMARY_METRIC: float(
                metrics["evaluation"]["test"][PRIMARY_METRIC]["mean"]
            ),
            SPECTRUM_METRIC: float(
                metrics["evaluation"]["test"][SPECTRUM_METRIC]["mean"]
            ),
            "prior_js_test": metrics["prior"]["vs_test_histogram"]["js_divergence"],
            "prior_trainable_params": metrics["prior"]["trainable_params"],
            "train_seconds": metrics["training"]["train_seconds"],
        }
    return table


def to_markdown(summary: dict) -> str:
    lines = [
        "# E1 fair comparison (reduced scope, test split, seeds 0-2)",
        "",
        f"Paper-reported (not locally executed): QCBM prior vs no prior, field MSE gain "
        f"{PAPER_REPORTED['field_mse_first_100_relative_gain_pct']} %, spectrum gain "
        f"{PAPER_REPORTED['spectrum_relative_gain_pct']} % (full budget, single unseeded run).",
        "",
        "## Systems",
        "",
        "| System | Role | Provenance | Scope | Runs | Field MSE, first 100 steps (mean ± sd) | Log-spectrum MSE | Prior JS to test histogram | Prior params | Stored numbers | Train seconds (mean) | Status |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for arm in summary["arms"].values():
        runs = f"{arm['successful_runs']} / {arm['expected_runs']}"
        if arm["status"] != "COMPLETE":
            lines.append(
                f"| {arm['name']} | {arm['role']} | {arm['provenance']} | {arm['scope']} | {runs} "
                f"| — | — | — | — | — | — | {arm['status']} |"
            )
            continue
        primary, spectrum, js = (
            arm[PRIMARY_METRIC],
            arm[SPECTRUM_METRIC],
            arm["prior_js_test"],
        )
        js_cell = (
            "n/a" if math.isnan(js["mean"]) else f"{js['mean']:.4g} ± {js['sd']:.2g}"
        )
        lines.append(
            f"| {arm['name']} | {arm['role']} | {arm['provenance']} | {arm['scope']} | {runs} "
            f"| {primary['mean']:.3f} ± {primary['sd']:.3f} | {spectrum['mean']:.1f} ± {spectrum['sd']:.1f} "
            f"| {js_cell} | {arm['prior_trainable_params']} | {arm['prior_stored_numbers']} "
            f"| {np.mean(arm['train_seconds']):.0f} | {arm['status']} |"
        )
    lines += [
        "",
        "## Paired differences by seed (first − second; negative means the first arm is better)",
        "",
        "| Pair | Claim | Comparison status | Field MSE: mean ± sd | Same sign | Verdict | Log-spectrum MSE: mean ± sd | Verdict | Note |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for pair in summary["pairs"]:
        name = f"{ARMS[pair['first']][0]} − {ARMS[pair['second']][0]}"
        if pair["status"] == "EVIDENCE_MISSING":
            lines.append(
                f"| {name} | {pair['claim']} | EVIDENCE_MISSING | — | — | — | — | — | {pair['note']} |"
            )
            continue
        primary, spectrum = pair[PRIMARY_METRIC], pair[SPECTRUM_METRIC]
        lines.append(
            f"| {name} | {pair['claim']} | {pair['status']} "
            f"| {primary['mean_difference']:+.3f} ± {primary['sd_difference']:.3f} "
            f"| {'yes' if primary['same_sign'] else 'no'} | {primary['verdict']} "
            f"| {spectrum['mean_difference']:+.1f} ± {spectrum['sd_difference']:.1f} "
            f"| {spectrum['verdict']} | {pair['note']} |"
        )
    lines += [
        "",
        "## Paper-text loss, prior weight 1e4, seed 0 (preliminary, single seed)",
        "",
        "| Run | Prior params | Field MSE, first 100 steps | Log-spectrum MSE | Prior JS to test histogram | Train seconds | Status |",
        "|---|---|---|---|---|---|---|",
    ]
    for label, row in summary["paper_text_loss_seed0"].items():
        if row["status"] != "COMPLETED":
            lines.append(
                f"| {DIAGNOSTIC_RUNS[label]} | — | — | — | — | — | {row['status']} |"
            )
            continue
        lines.append(
            f"| {DIAGNOSTIC_RUNS[label]} | {row['prior_trainable_params']} | {row[PRIMARY_METRIC]:.4g} "
            f"| {row[SPECTRUM_METRIC]:.4g} | {row['prior_js_test']:.4g} | {row['train_seconds']:.0f} | COMPLETED |"
        )
    storage = summary["storage"]
    lines += [
        "",
        "## Storage (C5 arithmetic, float32)",
        "",
        f"Raw training values the prior is fitted on: {storage['raw_training_numbers']:,} numbers, "
        f"{storage['raw_training_bytes'] / 1e6:.1f} MB.",
        "",
        "| Prior | Stored numbers | Bytes | Raw data : prior | Histogram : prior |",
        "|---|---|---|---|---|",
    ]
    for label, row in storage["priors"].items():
        lines.append(
            f"| {ARMS[label][0]} | {row['stored_numbers']} | {row['bytes']} "
            f"| {row['ratio_raw_data_to_prior']:.3g} : 1 | {row['ratio_histogram_to_prior']:.2f} : 1 |"
        )
    if summary["excluded_attempts"]:
        lines += ["", "## Excluded attempts", ""]
        lines += [
            f"- {entry['label']} seed {entry['seed']}: {entry['status']} (`{entry['run_dir']}`)"
            for entry in summary["excluded_attempts"]
        ]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sweep-dir", type=Path, action="append", required=True)
    parser.add_argument("--diag-dir", type=Path, action="append", required=True)
    parser.add_argument("--out", type=Path, required=True, help="Output directory")
    args = parser.parse_args()

    runs, excluded = collect_runs(args.sweep_dir, list(ARMS))
    arms = {label: summarize_arm(label, records) for label, records in runs.items()}
    pairs = []
    for first, second, claim, status, note in PAIRS:
        row = {
            "first": first,
            "second": second,
            "claim": claim,
            "status": status,
            "note": note,
        }
        if arms[first]["status"] != "COMPLETE" or arms[second]["status"] != "COMPLETE":
            row["status"] = "EVIDENCE_MISSING"
        else:
            for metric in (PRIMARY_METRIC, SPECTRUM_METRIC):
                row[metric] = paired_comparison(
                    seed_values(runs[first], metric), seed_values(runs[second], metric)
                )
        pairs.append(row)
    code_states = sorted(
        {
            json.dumps(record["code"], sort_keys=True)
            for arm in runs.values()
            for record in arm.values()
        }
    )
    summary = {
        "primary_metric": f"test.{PRIMARY_METRIC}",
        "separation_rule": "all paired differences same sign and |mean| > 2 x sd",
        "paper_reported": PAPER_REPORTED,
        "arms": arms,
        "pairs": pairs,
        "paper_text_loss_seed0": diagnostic_runs(args.diag_dir),
        "storage": storage_table(arms, runs),
        "excluded_attempts": excluded,
        "code_states": code_states,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "e1_fair_comparison.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    table = to_markdown(summary)
    (args.out / "e1_fair_comparison.md").write_text(table)
    print(table)


if __name__ == "__main__":
    main()
