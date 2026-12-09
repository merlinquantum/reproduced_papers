"""Phase 5 master comparison table, generated from structured run artifacts.

Usage (from the paper folder)::

    python utils/compare_phase5.py --c1-run outdir/run_E3 --c1-run outdir/run_PKQRC \
        --c1-run outdir/run_CONTROLS --c3-run outdir/run_E5 --c3-run outdir/run_PQGP

For every system it reports: role, provenance, scope, successful / expected fits, mean MAE
with the unit SE and the seed SD, the paired verdict against the paper's model (2-SE rule,
bootstrap CI), the resources, and the median per-fit wall-clock from the
``TRAIN_FIT_COMPLETED`` log timestamps (1 s resolution). Paper-reported values are listed
separately. The table is written to ``results/phase5_comparison.json`` and ``.md``.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

PAPER_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PAPER_DIR))
sys.path.insert(0, str(PAPER_DIR.parents[1]))

from lib import analysis  # noqa: E402
from summarize_results import _load  # noqa: E402

SYSTEMS = {
    "c1": {
        "kqrc_rm": (
            "paper method",
            "KQRC-RM, 15 qubits/customer, 4096 shots, phi in 2 values",
        ),
        "esn_krr": (
            "paper baseline",
            "ESN per customer, 50-200 units, 27 configurations",
        ),
        "esn_krr_joint": (
            "Phase 1 baseline B2",
            "joint ESN, 50-200 units, 27 configurations",
        ),
        "rbf_krr_lag": ("Phase 1 baseline B3", "RBF-KRR on lags, no reservoir"),
        "ridge_lag": ("Phase 1 baseline B4", "ridge on lags"),
        "persistence": ("paper baseline (naive)", "last value"),
        "sbr_krr": (
            "Phase 5 control (b)",
            "stochastic binary reservoir, 15 bits/customer, 4096 shots, g in 2 values",
        ),
        "moving_average": (
            "Phase 5 post-hoc mechanism control (c)",
            "mean of last L hours, L in 4 values",
        ),
        "pkqrc_merlin": (
            "Phase 4 MerLin adaptation",
            "6 modes / 3 photons per customer, FOCK + PNR, 4096 shots",
        ),
    },
    "c3": {
        "qgp": (
            "paper method",
            "QGP, 5 qubits, adjacent-pair projected kernel, 50 Adam iterations",
        ),
        "gp_lmc": ("paper baseline", "LMC GP rank 2, RBF, 300 iterations x 5 restarts"),
        "gp_rbf": ("Phase 1 baseline B2", "shared RBF GP, 300 x 5"),
        "gp_matern52": ("Phase 1 baseline B2", "shared Matern-5/2 GP, 300 x 5"),
        "gp_rq": ("Phase 1 baseline B2", "shared RQ GP, 300 x 5"),
        "persistence": ("paper baseline (naive)", "last value"),
        "pqgp_merlin": (
            "Phase 4 MerLin adaptation",
            "5 modes / 3 photons, FOCK amplitudes, 50 Adam iterations",
        ),
    },
}
FOCUS = {"c1": "kqrc_rm", "c3": "qgp"}
EXPERIMENT = {"c1": "kqrc_benchmark", "c3": "qgp_groups"}
SCOPE_KEY = {"c1": "triplet", "c3": "group"}
PAPER = {
    "c1": "paper (triplet B, E.ON data): KQRC-RM 0.10 (sim), 0.34 (hw); ESN-KRR 0.16; naive 0.36; claimed +36.92%",
    "c3": "paper (group A, E.ON data): QGP 0.16 (sim), 0.24 (hw); MO-GP 0.41; naive 0.28; claimed +62.01%",
}
FIT_LINE = re.compile(
    r"^(\S+ \S+) \| INFO \| lib\.experiments \| TRAIN_FIT_COMPLETED \| .*?model=(\w+)"
)


def _fit_times(run_dir: Path) -> dict:
    """Seconds between consecutive TRAIN_FIT_COMPLETED lines, attributed to the later model."""
    times, previous = {}, None
    for line in (run_dir / "run.log").read_text(encoding="utf-8").splitlines():
        if "DATASET_READY" in line:
            previous = datetime.strptime(line[:19], "%Y-%m-%d %H:%M:%S")
        m = FIT_LINE.match(line)
        if m:
            now = datetime.strptime(m.group(1)[:19], "%Y-%m-%d %H:%M:%S")
            if previous is not None:
                times.setdefault(m.group(2), []).append(
                    (now - previous).total_seconds()
                )
            previous = now
    return times


def build(claim: str, specs: list[str]) -> dict:
    loaded = [_load(spec) for spec in specs]
    if {m["experiment"] for m, _, _ in loaded} != {EXPERIMENT[claim]}:
        raise SystemExit(f"{claim}: runs must all be {EXPERIMENT[claim]}")
    fingerprints = {s["dataset_fingerprint"] for _, _, s in loaded}
    if len(fingerprints) != 1:
        raise SystemExit(f"{claim}: runs use different data {fingerprints}")
    records = [r for _, rows, _ in loaded for r in rows]
    unit_keys = analysis.UNIT_KEYS[EXPERIMENT[claim]]
    times, provenance = {}, {}
    for _, rows, source in loaded:
        for model, t in _fit_times(Path(source["run_dir"])).items():
            times.setdefault(model, []).extend(t)
        for model in {r["model"] for r in rows}:
            if model in provenance:
                raise SystemExit(f"{claim}: model {model} appears in two runs")
            provenance[model] = source["run_dir"]
    focus_errors = analysis.unit_errors(records, FOCUS[claim], unit_keys)
    n_units = len(focus_errors)
    rows_out = []
    for model, (role, resources) in SYSTEMS[claim].items():
        if model not in provenance:
            rows_out.append(
                {"system": model, "role": role, "status": "EVIDENCE_MISSING"}
            )
            continue
        rec = [r for r in records if r["model"] == model]
        seeds = sorted(
            {r["model_seed"] for r in rec}, key=lambda s: -1 if s is None else s
        )
        expected = n_units * len(seeds)
        maes = [r["mae"] for r in rec]
        if len(rec) != expected or not all(math.isfinite(v) for v in maes):
            raise SystemExit(
                f"{claim}: {model} has {len(rec)} records, expected {expected}"
            )
        errors = analysis.unit_errors(records, model, unit_keys)
        summary = analysis.model_summary(errors)
        per_seed = [
            np.mean([r["mae"] for r in rec if r["model_seed"] == s]) for s in seeds
        ]
        row = {
            "system": model,
            "role": role,
            "provenance": f"local run {provenance[model]}",
            "scope": "substitute-data, simulator"
            + (", MerLin adaptation" if "merlin" in model else ""),
            "records_successful_expected": f"{len(rec)}/{expected}",
            "mean_mae_kwh": summary["mean"],
            "se_units": summary["se"],
            "seed_sd": float(np.std(per_seed, ddof=1)) if len(per_seed) > 1 else None,
            "matching_basis": "same units, windows, scaling, metric and training-only selection",
            "resources": resources,
            "median_fit_seconds": float(np.median(times[model]))
            if model in times
            else None,
            "status": "COMMENSURABLE",
        }
        if model != FOCUS[claim]:
            row["paired_vs_paper_method"] = analysis.paired_comparison(
                focus_errors, errors
            )
        rows_out.append(row)
    return {
        "claim": claim.upper(),
        "units": n_units,
        "paper_reported": PAPER[claim],
        "paper_vs_local": "PARTIALLY_COMMENSURABLE (different data: compare relative improvements only)",
        "systems": rows_out,
        "sources": [s for _, _, s in loaded],
    }


def _markdown(table: dict) -> str:
    lines = [
        f"### {table['claim']} ({table['units']} customer x window units)",
        f"Paper-reported (not local): {table['paper_reported']}",
        "",
        "| System | Role | Records (ok/expected; units x seeds) | MAE kWh (SE) | Seed SD | Paper method vs system: improvement [95% CI], 2-SE verdict | Median s/fit | Status |",
        "|---|---|---:|---|---:|---|---:|---|",
    ]
    for r in table["systems"]:
        if r["status"] != "COMMENSURABLE":
            lines.append(
                f"| {r['system']} | {r['role']} | - | - | - | - | - | {r['status']} |"
            )
            continue
        p = r.get("paired_vs_paper_method")
        cmp = (
            f"{p['improvement']:+.1%} [{p['improvement_ci95'][0]:+.1%}, {p['improvement_ci95'][1]:+.1%}], {p['verdict_2se']}"
            if p
            else "(reference)"
        )
        sd = f"{r['seed_sd']:.4f}" if r["seed_sd"] is not None else "-"
        t = (
            f"{r['median_fit_seconds']:.0f}"
            if r["median_fit_seconds"] is not None
            else "-"
        )
        lines.append(
            f"| {r['system']} | {r['role']} | {r['records_successful_expected']} | {r['mean_mae_kwh']:.4f} ({r['se_units']:.4f}) | {sd} | {cmp} | {t} | {r['status']} |"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--c1-run", action="append", required=True)
    parser.add_argument("--c3-run", action="append", required=True)
    parser.add_argument("--results-dir", default=str(PAPER_DIR / "results"))
    args = parser.parse_args()
    tables = [build("c1", args.c1_run), build("c3", args.c3_run)]
    out = Path(args.results_dir)
    out.mkdir(parents=True, exist_ok=True)
    payload = {
        "decision_rule": "paired over units; stochastic models seed-averaged per unit; "
        "|mean diff| > 2 SE counts; bootstrap 95% CI of 1 - MAE_paper_method / MAE_system "
        "(positive = paper method better)",
        "machine": "one remote machine (NVIDIA H100 PCIe); CPU for GP runs",
        "tables": tables,
    }
    (out / "phase5_comparison.json").write_text(json.dumps(payload, indent=2) + "\n")
    md = "\n\n".join(_markdown(t) for t in tables)
    (out / "phase5_comparison.md").write_text(md + "\n")
    print(md)


if __name__ == "__main__":
    main()
