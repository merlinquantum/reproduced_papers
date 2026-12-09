"""Phase 5 comparison table: trained quantum / photonic models vs the classical baselines B1-B4.

Reads only ``records.json`` / ``metrics.json`` of completed runs and applies the
protocol frozen in ``LOG.md`` ("Phase 5 Comparison Plan"):

- interpolation: train MSE <= 1e-8;
- "far from MNLS": every repetition of a group interpolates, the median rel.
  distance exceeds 0.1 and the smallest exceeds 0.05;
- test MSE vs B1 (MNLS) is a paired difference on the same data repetition,
  counted only when |mean| > 2 SE (otherwise a tie).

Usage (from the paper folder)::

    python utils/compare_phase5.py --e11 outdir/run_20261207-163420 \
        --p11 outdir/run_20261208-194031 --p11-superseded outdir/run_20261208-152734 \
        --phase3-summary results/phase3_summary.json
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _results_io import RESULTS_DIR, load_run, scope_label  # noqa: E402

INTERPOLATION_MSE = 1e-8
FAR_MEDIAN = 0.1
FAR_MINIMUM = 0.05
BASELINES = {
    "B1_mnls_test_mse": "B1 MNLS",
    "B2_rf_D16M_test_mse": "B2 RF (D = 16M)",
    "B3_ridge_cv_test_mse": "B3 ridge-CV",
    "B4_rbf_cv_test_mse": "B4 RBF-CV",
}
SYSTEMS = {
    "e11": {
        "label": "VQC (E11, qubit)",
        "extension_label": "advantage evidence (B1-B4 ran under identical conditions)",
        "case": ("encoding", "n"),
        "group": ("depth", "init", "optimizer"),
        "expected": (360, 30),
    },
    "p11": {
        "label": "photonic, parity (P11, MerLin adaptation)",
        "extension_label": "advantage evidence (B1-B4 ran under identical conditions)",
        "case": ("encoding", "n_photons", "n_modes"),
        "group": ("init",),
        "expected": (50, 25),
    },
    "p11_superseded": {
        "label": "photonic, mean_n0 (P11, superseded)",
        "extension_label": "superseded; not used for any outcome",
        "case": ("encoding", "n_photons", "n_modes"),
        "group": ("init",),
        "expected": (50, 25),
    },
}


def mean_se(values: list[float]) -> dict:
    """Mean, standard error and count; SE is NaN for fewer than two values."""
    n = len(values)
    mean = statistics.fmean(values) if n else math.nan
    se = statistics.stdev(values) / math.sqrt(n) if n > 1 else math.nan
    return {"mean": mean, "se": se, "n": n}


def split_records(records: list, system: dict) -> tuple[list, list]:
    """Separate fits from baseline rows and check counts, keys and finiteness.

    Raises
    ------
    ValueError
        On a count mismatch, a duplicate key, or a non-finite metric.
    """
    fits = [r for r in records if not r.get("baseline")]
    baselines = [r for r in records if r.get("baseline")]
    expected_fits, expected_baselines = system["expected"]
    if (len(fits), len(baselines)) != (expected_fits, expected_baselines):
        raise ValueError(
            f"expected {expected_fits} fits and {expected_baselines} baseline rows, "
            f"found {len(fits)} and {len(baselines)}"
        )
    fit_keys = [
        tuple(f[k] for k in system["case"] + system["group"]) + (f["repetition"],)
        for f in fits
    ]
    base_keys = [
        tuple(b[k] for k in system["case"]) + (b["repetition"],) for b in baselines
    ]
    for keys, kind in ((fit_keys, "fit"), (base_keys, "baseline")):
        if len(set(keys)) != len(keys):
            raise ValueError(f"duplicate {kind} keys")
    for f in fits:
        for field in ("train_mse", "test_mse", "rel_distance", "norm_ratio"):
            if not math.isfinite(f[field]):
                raise ValueError(f"non-finite {field} in fit {f}")
    for b in baselines:
        for field in BASELINES:
            if not math.isfinite(b[field]):
                raise ValueError(f"non-finite {field} in baseline {b}")
    return fits, baselines


def summarise_system(name: str, run_dir: str) -> dict:
    """Per-case comparison rows for one system."""
    system = SYSTEMS[name]
    run_path, metrics, records = load_run(run_dir)
    fits, baselines = split_records(records, system)
    base_by_key = {
        tuple(b[k] for k in system["case"]) + (b["repetition"],): b for b in baselines
    }
    cases = sorted({tuple(f[k] for k in system["case"]) for f in fits}, key=str)
    rows = []
    for case in cases:
        case_fits = [f for f in fits if tuple(f[k] for k in system["case"]) == case]
        interpolating = [f for f in case_fits if f["train_mse"] <= INTERPOLATION_MSE]
        groups: dict[tuple, list] = {}
        for f in case_fits:
            groups.setdefault(tuple(f[k] for k in system["group"]), []).append(f)
        eligible = {
            g: v
            for g, v in groups.items()
            if all(f["train_mse"] <= INTERPOLATION_MSE for f in v)
        }
        far = {
            g: statistics.median(f["rel_distance"] for f in v) > FAR_MEDIAN
            and min(f["rel_distance"] for f in v) > FAR_MINIMUM
            for g, v in eligible.items()
        }
        eligible_diffs = {}
        for g, v in eligible.items():
            diffs = [
                f["test_mse"]
                - base_by_key[case + (f["repetition"],)]["B1_mnls_test_mse"]
                for f in v
            ]
            stats = mean_se(diffs)
            stats["exceeds_2se"] = bool(abs(stats["mean"]) > 2 * stats["se"])
            eligible_diffs[str(g)] = stats
        paired = [
            f["test_mse"] - base_by_key[case + (f["repetition"],)]["B1_mnls_test_mse"]
            for f in interpolating
        ]
        case_baselines = [
            b for b in baselines if tuple(b[k] for k in system["case"]) == case
        ]
        rows.append(
            {
                "case": list(case),
                "fits": len(case_fits),
                "interpolating": len(interpolating),
                "n_parameters": sorted({f["n_parameters"] for f in case_fits}),
                "n_features": case_baselines[0]["n_features"],
                "M": case_baselines[0]["M"],
                "groups": len(groups),
                "eligible_groups": len(eligible),
                "far_from_mnls_groups": sum(far.values()),
                "eligible_test_mse_vs_mnls": eligible_diffs,
                "interpolating_rel_distance_median": statistics.median(
                    f["rel_distance"] for f in interpolating
                )
                if interpolating
                else None,
                "interpolating_rel_distance_range": [
                    min(f["rel_distance"] for f in interpolating),
                    max(f["rel_distance"] for f in interpolating),
                ]
                if interpolating
                else None,
                "interpolating_norm_ratio_min": min(
                    f["norm_ratio"] for f in interpolating
                )
                if interpolating
                else None,
                "interpolating_test_mse": mean_se(
                    [f["test_mse"] for f in interpolating]
                ),
                "interpolating_test_mse_minus_mnls": mean_se(paired),
                "interpolating_closer_to_target_than_mnls": sum(
                    f["rel_distance_to_target"]
                    < base_by_key[case + (f["repetition"],)][
                        "mnls_rel_distance_to_target"
                    ]
                    for f in interpolating
                ),
                "baselines": {
                    label: mean_se([b[field] for b in case_baselines])
                    for field, label in BASELINES.items()
                },
                "fit_seconds_total": sum(f["fit_seconds"] for f in case_fits)
                if all("fit_seconds" in f for f in case_fits)
                else None,
            }
        )
    return {
        "system": system["label"],
        "extension_label": system["extension_label"],
        "run": f"outdir/{run_path.name}",
        "scope": scope_label(metrics["experiment"])
        + ("; superseded readout" if name == "p11_superseded" else ""),
        "fits": len(fits),
        "baseline_rows": len(baselines),
        "expected": list(system["expected"]),
        "wall_clock_seconds": metrics["wall_clock_seconds"],
        "rows": rows,
    }


def fmt(stats: dict, digits: int = 3) -> str:
    """Format mean (SE) for the Markdown table."""
    if not stats["n"]:
        return "-"
    se = "n = 1" if math.isnan(stats["se"]) else f"{stats['se']:.{digits}f}"
    return f"{stats['mean']:.{digits}f} ({se})"


def markdown(result: dict) -> str:
    """Render the comparison as Markdown."""
    lines = [
        "# Phase 5 comparison (generated by utils/compare_phase5.py)",
        "",
        "Protocol: `LOG.md`, Phase 5 Comparison Plan — 2026-12-09T09:05Z. Interpolation is train MSE <= 1e-8.",
        "Test MSE is mean (SE) over the fits or data repetitions shown.",
        "",
        "## Analytic-baseline claims (from Phase 3, `results/phase3_summary.json`)",
        "",
        "| Claim | Result | Run | Scope |",
        "|---|---|---|---|",
    ]
    for row in result["analytic"]:
        lines.append(
            f"| {row['claim']} | {row['result']} | `{row['run']}` | {row['scope']} |"
        )
    for block in result["systems"]:
        lines += [
            "",
            f"## C11: {block['system']} vs B1-B4",
            "",
            f"Run `{block['run']}`; {block['fits']}/{block['expected'][0]} fits and "
            f"{block['baseline_rows']}/{block['expected'][1]} baseline rows; wall-clock "
            f"{block['wall_clock_seconds']:.0f} s for the whole run; scope: {block['scope']}.",
            f"Extension label: **{block['extension_label']}**.",
            "",
            "| Case | M | features | quantum params | interpolating | far-from-MNLS groups (eligible / all) "
            "| median rel. distance (interp.) | min norm ratio | test MSE interp. | interp. - B1 | B1 MNLS "
            "| B2 RF 16M | B3 ridge-CV | B4 RBF-CV |",
            "|---|---:|---:|---|---:|---|---:|---:|---|---|---|---|---|---|",
        ]
        for r in block["rows"]:
            median = r["interpolating_rel_distance_median"]
            ratio = r["interpolating_norm_ratio_min"]
            lines.append(
                "| "
                + " | ".join(
                    [
                        ",".join(map(str, r["case"])),
                        str(r["M"]),
                        str(r["n_features"]),
                        "/".join(map(str, r["n_parameters"])),
                        f"{r['interpolating']}/{r['fits']}",
                        f"{r['far_from_mnls_groups']} of {r['eligible_groups']} / {r['groups']}",
                        "-" if median is None else f"{median:.2f}",
                        "-" if ratio is None else f"{ratio:.2f}",
                        fmt(r["interpolating_test_mse"]),
                        fmt(r["interpolating_test_mse_minus_mnls"]),
                    ]
                    + [fmt(r["baselines"][label]) for label in BASELINES.values()]
                )
                + " |"
            )
        eligible = [
            (",".join(map(str, r["case"])), g, s)
            for r in block["rows"]
            for g, s in r["eligible_test_mse_vs_mnls"].items()
        ]
        if eligible:
            lines += [
                "",
                "Eligible groups (all repetitions interpolate), paired test MSE - B1:",
                "",
            ]
            for case, group, s in eligible:
                verdict = "exceeds 2 SE" if s["exceeds_2se"] else "tie (within 2 SE)"
                lines.append(f"- {case}, {group}: {fmt(s, 4)}, {verdict}")
        else:
            lines += [
                "",
                "No eligible group: the far-from-MNLS rule (R3) is not evaluable.",
            ]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--e11", required=True)
    parser.add_argument("--p11", required=True)
    parser.add_argument("--p11-superseded", required=True)
    parser.add_argument("--phase3-summary", required=True)
    parser.add_argument("--name", default="phase5_comparison")
    args = parser.parse_args()
    phase3 = json.loads(Path(args.phase3_summary).read_text(encoding="utf-8"))
    result = {
        "analytic": [
            {key: phase3[e][key] for key in ("claim", "result", "run", "scope")}
            for e in ("e2", "e3", "e4")
        ],
        "systems": [
            summarise_system("e11", args.e11),
            summarise_system("p11", args.p11),
            summarise_system("p11_superseded", args.p11_superseded),
        ],
    }
    RESULTS_DIR.mkdir(exist_ok=True)
    json_path = RESULTS_DIR / f"{args.name}.json"
    md_path = RESULTS_DIR / f"{args.name}.md"
    json_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    md_path.write_text(markdown(result), encoding="utf-8")
    print(json_path)
    print(md_path)


if __name__ == "__main__":
    main()
