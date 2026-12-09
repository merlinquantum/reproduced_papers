"""Summarise the Phase 4 photonic runs (P5, P11) under the predeclared rules R1-R3.

Usage::

    python utils/summarize_photonic.py --p5 <P5 run dir> [--p11 <P11 run dir>] [--name <stem>]

Writes ``results/<stem>.json`` and ``results/<stem>.md`` (default stem ``phase4_summary``). The rules
are those of ``LOG.md``, Phase 4 Adaptation Plan; quantities marked ``post_hoc`` were
added after seeing the P5 results and are labelled as such everywhere.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict

import numpy as np
from _results_io import RESULTS_DIR, load_run, scope_label

CONTROL_ARM = "unitary_2design"
PHOTONIC_ARM = "photonic"


def _ratio_ci(a: dict, b: dict) -> dict:
    """Ratio of two means with a delta-method 95% interval."""
    ratio = a["mean"] / b["mean"]
    rel_se = math.sqrt((a["se"] / a["mean"]) ** 2 + (b["se"] / b["mean"]) ** 2)
    return {
        "ratio": ratio,
        "ci_low": ratio * (1 - 1.96 * rel_se),
        "ci_high": ratio * (1 + 1.96 * rel_se),
    }


def _mean_se(values) -> dict:
    values = np.asarray(values, dtype=float)
    return {
        "mean": float(values.mean()),
        "se": float(values.std(ddof=1) / math.sqrt(values.size)),
    }


def summarize_p5(metrics: dict, records: list) -> dict:
    groups = metrics["groups"]
    by_arm = defaultdict(list)
    for key, group in groups.items():
        by_arm[key.split(",")[0]].append(group)
    r1 = {
        arm: {
            "inside_ci": sum(g["two_design_inside_ci"] for g in rows),
            "groups": len(rows),
            "ratio_range": [
                min(g["ratio_to_two_design"] for g in rows),
                max(g["ratio_to_two_design"] for g in rows),
            ],
        }
        for arm, rows in by_arm.items()
    }
    r1["control_valid"] = r1[CONTROL_ARM]["inside_ci"] >= 10
    r2 = {}
    for key, entry in metrics["concentration"].items():
        fit = entry["loglog_slope_var_x_vs_N"]
        contains = fit["ci_low"] <= -1.0 <= fit["ci_high"]
        r2[key] = {
            "slope": fit["slope"],
            "ci": [fit["ci_low"], fit["ci_high"]],
            "verdict": "contains -1 (concentrated like the 2-design models)"
            if contains
            else (
                "entirely above -1 (less concentrated)"
                if fit["ci_low"] > -1.0
                else "entirely below -1"
            ),
        }
    # Post hoc (added after seeing P5): the photonic/control comparison on matched Fock spaces.
    cells = defaultdict(list)
    for r in records:
        cells[(r["arm"], r["encoding"], r["n_photons"], r["n_modes"])].append(r)
    post_hoc = {}
    for (arm, encoding, n, m), rows in sorted(cells.items()):
        if arm != PHOTONIC_ARM:
            continue
        control = cells[(CONTROL_ARM, encoding, n, m)]
        var_ratio = _ratio_ci(
            _mean_se([r["var_x"] for r in rows]),
            _mean_se([r["var_x"] for r in control]),
        )

        def nonconstant_norm_sq(r):
            return r["norm_sq_real_p_pos"] - r["spectrum_size_positive"] * (
                r["c0_real"] ** 2 + r["c0_imag"] ** 2
            )

        post_hoc[f"{encoding},n={n},m={m}"] = {
            "N": rows[0]["N"],
            "var_x_photonic": _mean_se([r["var_x"] for r in rows])["mean"],
            "var_x_control": _mean_se([r["var_x"] for r in control])["mean"],
            "var_x_ratio_photonic_over_control": var_ratio,
            "c0_sq_photonic": float(
                np.mean([r["c0_real"] ** 2 + r["c0_imag"] ** 2 for r in rows])
            ),
            "c0_sq_control": float(
                np.mean([r["c0_real"] ** 2 + r["c0_imag"] ** 2 for r in control])
            ),
            "nonconstant_norm_sq_photonic": float(
                np.mean([nonconstant_norm_sq(r) for r in rows])
            ),
            "nonconstant_norm_sq_control": float(
                np.mean([nonconstant_norm_sq(r) for r in control])
            ),
            "spectrum_size_positive": rows[0]["spectrum_size_positive"],
        }
    slopes = {k: v["ci"] for k, v in r2.items()}
    overlap = {}
    for encoding in ("exponential", "photon_number"):
        a = slopes.get(f"{PHOTONIC_ARM},{encoding}")
        b = slopes.get(f"{CONTROL_ARM},{encoding}")
        if a and b:
            overlap[encoding] = bool(a[0] <= b[1] and b[0] <= a[1])
    return {
        "R1_norm_law": r1,
        "R2_concentration": r2,
        "post_hoc": {
            "per_group": post_hoc,
            "slope_cis_overlap_photonic_vs_control": overlap,
            "max_abs_diff_vs_permanent_reference": max(
                g.get("max_abs_diff_vs_permanent_reference", 0.0)
                for g in groups.values()
            ),
            "max_abs_var_identity_error": max(
                g["max_abs_var_identity_error"] for g in groups.values()
            ),
        },
    }


def summarize_p11(metrics: dict, records: list) -> dict:
    groups = metrics["groups"]
    fits = [r for r in records if "init" in r]
    eligible = {k: g for k, g in groups.items() if g["eligible"]}
    interpolated = [r for r in fits if r["train_mse"] <= metrics["interpolation_mse"]]
    return {
        "n_fits": len(fits),
        "n_interpolated": len(interpolated),
        "eligible": sorted(eligible),
        "far_from_mnls": sum(g["far_from_mnls_rule"] for g in eligible.values()),
        "worse_than_mnls_2se": sum(g["worse_than_mnls_2se"] for g in eligible.values()),
        "e34_holds": sum(g.get("e34_holds", 0) for g in groups.values()),
        "e35_holds": sum(g.get("e35_holds", 0) for g in groups.values()),
        "closer_to_target_than_mnls": sum(
            g.get("closer_to_target_than_mnls", 0) for g in groups.values()
        ),
        "rel_distance_range_interpolating": [
            min(r["rel_distance"] for r in interpolated),
            max(r["rel_distance"] for r in interpolated),
        ]
        if interpolated
        else None,
        "norm_ratio_min_interpolating": min(r["norm_ratio"] for r in interpolated)
        if interpolated
        else None,
        # R3 needs eligible groups; with none the comparison with E11 cannot be made.
        "R3_status": (
            "not evaluable: no (case, init) group interpolates in every repetition"
            if not eligible
            else (
                "preserved"
                if all(
                    g["far_from_mnls_rule"] and g["worse_than_mnls_2se"]
                    for g in eligible.values()
                )
                else "not preserved"
            )
        ),
        "train_mse_vs_mnls_test_mse": {
            key: {
                "train_mse_median": g["train_mse_median"],
                "mnls_test_mse_mean": metrics["baselines"][key.rsplit(",", 1)[0]][
                    "B1_mnls_test_mse"
                ]["mean"],
            }
            for key, g in groups.items()
        },
        "groups": groups,
        "baselines": metrics["baselines"],
    }


def _markdown(summary: dict) -> str:
    lines = [
        "# Phase 4 photonic summary (generated by utils/summarize_photonic.py)",
        "",
    ]
    if "p5" in summary:
        p5 = summary["p5"]
        lines += [
            f"## P5: random photonic Fourier models ({p5['scope']})",
            f"Source: `{p5['run']}`",
            "",
            "R1 (predeclared): E Sum|c|^2 vs the 2-design value (Tr O^2 + (Tr O)^2) / (N (N+1)).",
            "",
            "| Arm | Prediction inside 95% CI | Ratio measured / 2-design |",
            "|---|---:|---|",
        ]
        for arm in (PHOTONIC_ARM, CONTROL_ARM):
            r = p5["R1_norm_law"][arm]
            lines.append(
                f"| {arm} | {r['inside_ci']}/{r['groups']} | {r['ratio_range'][0]:.2f} to {r['ratio_range'][1]:.2f} |"
            )
        lines += [
            "",
            f"Control valid (>= 10/12): {p5['R1_norm_law']['control_valid']}.",
            "",
            "R2 (predeclared): log-log slope of E Var_x f against N; the 2-design reference is -1.",
            "",
            "| Arm, encoding | Slope | 95% CI | Verdict |",
            "|---|---:|---|---|",
        ]
        for key, r in p5["R2_concentration"].items():
            lines.append(
                f"| {key} | {r['slope']:.3f} | [{r['ci'][0]:.3f}, {r['ci'][1]:.3f}] | {r['verdict']} |"
            )
        lines += [
            "",
            "Post hoc (added after seeing P5): photonic vs control on the same Fock space.",
            "",
            "| Encoding, n, m | N | Var_x f photonic | Var_x f control | Ratio [95% CI] | non-constant norm^2 photonic / control |",
            "|---|---:|---:|---:|---|---|",
        ]
        for key, g in p5["post_hoc"]["per_group"].items():
            r = g["var_x_ratio_photonic_over_control"]
            lines.append(
                f"| {key} | {g['N']} | {g['var_x_photonic']:.4f} | {g['var_x_control']:.4f} | "
                f"{r['ratio']:.2f} [{r['ci_low']:.2f}, {r['ci_high']:.2f}] | "
                f"{g['nonconstant_norm_sq_photonic']:.2f} / {g['nonconstant_norm_sq_control']:.2f} |"
            )
        lines.append("")
    if "p11" in summary:
        p11 = summary["p11"]
        lines += [
            f"## P11: trained photonic models vs MNLS ({p11['scope']})",
            f"Source: `{p11['run']}`",
            "",
            f"- Interpolating fits: {p11['n_interpolated']}/{p11['n_fits']}.",
            f"- Eligible (case, init) groups (all repetitions interpolate): {len(p11['eligible'])}.",
            f"- Far from MNLS: {p11['far_from_mnls']}/{len(p11['eligible'])}; test MSE worse than MNLS by > 2 SE: "
            f"{p11['worse_than_mnls_2se']}/{len(p11['eligible'])}.",
            f"- E34 holds in {p11['e34_holds']} and E35 in {p11['e35_holds']} of {p11['n_interpolated']} interpolating fits.",
            f"- Closer to beta* than MNLS: {p11['closer_to_target_than_mnls']}/{p11['n_interpolated']}.",
            f"- R3 (comparison with E11): {p11['R3_status']}.",
            "",
            "| Case, init | Interpolated | Median rel. distance | Min norm ratio | Test MSE - MNLS (SE) |",
            "|---|---:|---:|---:|---|",
        ]
        for key, g in p11["groups"].items():
            if g["n_interpolated"]:
                lines.append(
                    f"| {key} | {g['n_interpolated']}/{g['n_runs']} | {g['rel_distance_median']:.2f} | "
                    f"{g['norm_ratio_min']:.2f} | {g['test_mse_diff_vs_mnls_mean']:+.4f} ({g['test_mse_diff_vs_mnls_se']:.4f}) |"
                )
            else:
                lines.append(
                    f"| {key} | 0/{g['n_runs']} (median train MSE {g['train_mse_median']:.1e}) | - | - | - |"
                )
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--p5", help="P5 run directory")
    parser.add_argument("--p11", help="P11 run directory")
    parser.add_argument(
        "--name", default="phase4_summary", help="output file stem under results/"
    )
    args = parser.parse_args()
    if not (args.p5 or args.p11):
        parser.error("give --p5 and/or --p11")
    summary = {}
    for key, run_dir, fn in (
        ("p5", args.p5, summarize_p5),
        ("p11", args.p11, summarize_p11),
    ):
        if run_dir:
            run_path, metrics, records = load_run(run_dir)
            summary[key] = {
                "run": f"outdir/{run_path.name}",
                # Runs before the readout key existed used the mean photon number.
                "readout": metrics.get("readout", "mean_n0"),
                "scope": scope_label(metrics["experiment"]),
                **fn(metrics, records),
            }
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / f"{args.name}.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    (RESULTS_DIR / f"{args.name}.md").write_text(_markdown(summary), encoding="utf-8")
    print(_markdown(summary))


if __name__ == "__main__":
    main()
