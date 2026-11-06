"""Build the Phase 03 statistics tables from structured run artifacts.

Usage (from the paper folder):

    python utils/summarize_results.py \
        --identities outdir/phase03/identities/run_... \
        --scaling-probability outdir/phase03/scaling_probability/run_... \
        --scaling-overlap outdir/phase03/scaling_overlap/run_... \
        --adaptive-outcomes outdir/phase03/adaptive_outcomes/run_... \
        --algorithm1 outdir/phase03/algorithm1_shots/run_... \
        --gurvits outdir/phase03/gurvits/run_... \
        --out results

Every number is computed from each run's ``metrics.json`` at full precision.
Each run must have ``run_status.json`` with status ``COMPLETED``.
Writes ``<out>/phase03_summary.json`` and ``<out>/phase03_summary.md``.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def load_completed(run_dir: Path) -> dict:
    """Return the run's metrics after checking that the run completed."""
    status = json.loads((run_dir / "run_status.json").read_text())
    if status["status"] != "COMPLETED":
        raise ValueError(f"{run_dir} has status {status['status']}")
    metrics = json.loads((run_dir / status["metrics_path"]).read_text())
    metrics["_run_dir"] = str(run_dir)
    return metrics


def _seed_stats(values: list[float]) -> dict:
    array = np.asarray(values, dtype=float)
    return {
        "median": float(np.median(array)),
        "mean": float(array.mean()),
        "std": float(array.std(ddof=1)) if array.size > 1 else 0.0,
        "q25": float(np.quantile(array, 0.25)),
        "q75": float(np.quantile(array, 0.75)),
        "n": int(array.size),
    }


def summarize_identities(metrics: dict) -> dict:
    records = metrics["records"]
    return {
        "run_dir": metrics["_run_dir"],
        "instances": len(records),
        "instances_k_ge_1": sum(1 for record in records if record["k"] >= 1),
        "outcome_pairs_checked": sum(
            record.get("outcome_pairs_checked", 0) for record in records
        ),
        "seeds": sorted({record["seed"] for record in records}),
        "tolerance": metrics["summary"]["tolerance"],
        "all_passed": metrics["summary"]["all_passed"],
        "max_error_by_check": metrics["summary"]["max_error_by_check"],
    }


def summarize_scaling_probability(metrics: dict) -> dict:
    grouped: dict[tuple[int, int], list[dict]] = defaultdict(list)
    for record in metrics["records"]:
        grouped[(record["k"], record["r"])].append(record)
    cells = []
    for (k, r), group in sorted(grouped.items()):
        cells.append(
            {
                "k": k,
                "r": r,
                "terms": group[0]["terms"],
                "seconds": _seed_stats([g["seconds"] for g in group]),
            }
        )
    terms = np.array([cell["terms"] for cell in cells], dtype=float)
    seconds = np.array([cell["seconds"]["median"] for cell in cells])
    mask = terms >= 10
    slope = float(np.polyfit(np.log(terms[mask]), np.log(seconds[mask]), 1)[0])
    return {
        "run_dir": metrics["_run_dir"],
        "m": metrics["records"][0]["m"],
        "n": metrics["records"][0]["n"],
        "cells": cells,
        "loglog_slope_seconds_vs_terms": slope,
        "median_seconds_per_term": float(np.median(seconds[mask] / terms[mask])),
    }


def summarize_scaling_overlap(metrics: dict) -> dict:
    photon: dict[tuple[int, int], list[dict]] = defaultdict(list)
    adaptive: dict[int, list[dict]] = defaultdict(list)
    for record in metrics["records"]:
        if record["sweep"] == "photon_sweep":
            photon[(record["n"], record["r"])].append(record)
        else:
            adaptive[record["k"]].append(record)

    def method_stats(group: list[dict], method: str) -> dict | None:
        values = [
            g[f"{method}_seconds"] for g in group if g[f"{method}_seconds"] is not None
        ]
        return _seed_stats(values) if len(values) == len(group) else None

    photon_cells = [
        {
            "m": group[0]["m"],
            "n": n,
            "k": group[0]["k"],
            "r": r,
            "lemma1_terms": group[0]["lemma1_terms"],
            "eq34_terms": group[0]["eq34_terms"],
            "lemma1_seconds": method_stats(group, "lemma1"),
            "eq34_seconds": method_stats(group, "eq34"),
        }
        for (n, r), group in sorted(photon.items())
    ]
    peak_r = {}
    for n in sorted({cell["n"] for cell in photon_cells}):
        row = [cell for cell in photon_cells if cell["n"] == n]
        peak_r[str(n)] = max(row, key=lambda cell: cell["lemma1_seconds"]["median"])[
            "r"
        ]
    adaptive_cells = [
        {
            "m": group[0]["m"],
            "n": group[0]["n"],
            "r": group[0]["r"],
            "k": k,
            "lemma1_terms": group[0]["lemma1_terms"],
            "eq34_terms": group[0]["eq34_terms"],
            "lemma1_seconds": method_stats(group, "lemma1"),
            "eq34_seconds": method_stats(group, "eq34"),
        }
        for k, group in sorted(adaptive.items())
    ]
    lemma1_by_k = np.array(
        [cell["lemma1_seconds"]["median"] for cell in adaptive_cells]
    )
    terms = np.array([cell["lemma1_terms"] for cell in photon_cells], dtype=float)
    seconds = np.array([cell["lemma1_seconds"]["median"] for cell in photon_cells])
    mask = terms >= 100
    return {
        "run_dir": metrics["_run_dir"],
        "photon_cells": photon_cells,
        "adaptive_cells": adaptive_cells,
        "lemma1_peak_r_by_n": peak_r,
        "lemma1_loglog_slope_seconds_vs_terms": float(
            np.polyfit(np.log(terms[mask]), np.log(seconds[mask]), 1)[0]
        ),
        "lemma1_relative_spread_over_k": float(
            (lemma1_by_k.max() - lemma1_by_k.min()) / lemma1_by_k.mean()
        ),
        "max_lemma1_vs_eq34_abs_diff": metrics["summary"][
            "max_lemma1_vs_eq34_abs_diff"
        ],
        "eq34_untimed_points": sum(
            1 for cell in photon_cells if cell["eq34_seconds"] is None
        ),
    }


def summarize_adaptive_outcomes(metrics: dict) -> dict:
    grouped: dict[tuple[int, int, int], list[dict]] = defaultdict(list)
    for record in metrics["records"]:
        grouped[(record["m"], record["n"], record["k"])].append(record)
    cells = []
    for (m, n, k), group in sorted(grouped.items()):
        cells.append(
            {
                "m": m,
                "n": n,
                "k": k,
                "outcome_count_eq16": group[0]["outcome_count_eq16"],
                "eq16_matches_all_seeds": all(
                    g["outcome_count_nonzero"] == g["outcome_count_eq16"] for g in group
                ),
                "max_outcome_probability": _seed_stats(
                    [g["max_outcome_probability"] for g in group]
                ),
                "participation_ratio": _seed_stats(
                    [g["participation_ratio"] for g in group]
                ),
                "mean_detected_fraction": _seed_stats(
                    [g["mean_detected_fraction"] for g in group]
                ),
            }
        )
    return {
        "run_dir": metrics["_run_dir"],
        "cells": cells,
        "analytic": metrics["analytic"],
    }


def summarize_algorithm1(metrics: dict) -> dict:
    shots = [str(value) for value in metrics["summary"]["shots"]]
    by_form: dict[str, list[dict]] = defaultdict(list)
    for record in metrics["records"]:
        by_form[record["form"]].append(record)
    summary = {"run_dir": metrics["_run_dir"], "forms": {}}
    for form, records in sorted(by_form.items()):
        if form == "two_device":
            predicted = [r["prob_q"] * r["normalised_overlap"] for r in records]
        else:
            predicted = [
                2
                * r["prob_p"]
                * r["prob_q"]
                * r["normalised_overlap"]
                / (r["prob_p"] + r["prob_q"])
                for r in records
            ]
        error_vs_expectation = np.array(
            [
                [r["mean_abs_error_vs_algorithm_expectation"][t] for t in shots]
                for r in records
            ]
        )
        error_vs_overlap = np.array(
            [
                [r["mean_abs_error_vs_normalised_overlap"][t] for t in shots]
                for r in records
            ]
        )
        ratio = np.array(
            [r["algorithm_expectation"] / r["normalised_overlap"] for r in records]
        )
        mean_error = error_vs_expectation.mean(axis=0)
        summary["forms"][form] = {
            "records": len(records),
            "max_abs_expectation_minus_closed_form": float(
                max(
                    abs(r["algorithm_expectation"] - p)
                    for r, p in zip(records, predicted, strict=True)
                )
            ),
            "expectation_over_overlap": _seed_stats(ratio.tolist()),
            "mean_abs_error_vs_expectation_by_T": dict(
                zip(shots, mean_error.tolist(), strict=True)
            ),
            "mean_abs_error_vs_normalised_overlap_by_T": dict(
                zip(shots, error_vs_overlap.mean(axis=0).tolist(), strict=True)
            ),
            "loglog_slope_error_vs_T": float(
                np.polyfit(np.log10([int(t) for t in shots]), np.log10(mean_error), 1)[
                    0
                ]
            ),
        }
    summary["single_device_skipped_no_distinct_pair"] = metrics["summary"][
        "single_device_skipped_no_distinct_pair"
    ]
    return summary


def summarize_gurvits(metrics: dict) -> dict:
    grouped: dict[tuple[str, int], list[dict]] = defaultdict(list)
    for record in metrics["records"]:
        grouped[(record["kind"], record["size"])].append(record)
    cells = []
    for (kind, size), group in sorted(grouped.items()):
        samples = list(group[0]["mean_abs_error"])
        errors = np.array(
            [[g["mean_abs_error"][s] for s in samples] for g in group]
        ).mean(axis=0)
        scaled = np.array(
            [[g["scaled_error"][s] for s in samples] for g in group]
        ).mean(axis=0)
        cells.append(
            {
                "kind": kind,
                "size": size,
                "seeds": len(group),
                "mean_abs_permanent": float(np.mean([g["exact_abs"] for g in group])),
                "mean_norm_bound": float(np.mean([g["norm_bound"] for g in group])),
                "mean_abs_error_by_samples": dict(
                    zip(samples, errors.tolist(), strict=True)
                ),
                "max_scaled_error": float(scaled.max()),
                "loglog_slope_error_vs_samples": float(
                    np.polyfit(
                        np.log10([int(s) for s in samples]), np.log10(errors), 1
                    )[0]
                ),
            }
        )
    return {"run_dir": metrics["_run_dir"], "cells": cells}


def _markdown(summary: dict) -> str:
    lines = ["# Phase 03 summary (generated by utils/summarize_results.py)", ""]
    ident = summary["identities"]
    lines += [
        "## E1-E3 identities",
        "",
        f"- Instances: {ident['instances']} ({ident['instances_k_ge_1']} with k >= 1), seeds {ident['seeds']}; "
        f"outcome pairs checked: {ident['outcome_pairs_checked']}; tolerance {ident['tolerance']:.0e}; "
        f"all passed: {ident['all_passed']}.",
        "",
        "| Check | Max abs error |",
        "|---|---:|",
    ]
    lines += [
        f"| {key} | {value:.2e} |"
        for key, value in sorted(ident["max_error_by_check"].items())
    ]

    prob = summary["scaling_probability"]
    k_values = sorted({cell["k"] for cell in prob["cells"]})
    r_values = sorted({cell["r"] for cell in prob["cells"]})
    lookup = {(cell["k"], cell["r"]): cell for cell in prob["cells"]}
    lines += [
        "",
        f"## E4a Eq. 28 cost (m = {prob['m']}, n = {prob['n']}; median ms over seeds, terms in parentheses)",
        "",
        "| k \\ r | " + " | ".join(str(r) for r in r_values) + " |",
        "|---|" + "---:|" * len(r_values),
    ]
    for k in k_values:
        row = [
            f"{1e3 * lookup[(k, r)]['seconds']['median']:.2f} ({lookup[(k, r)]['terms']})"
            for r in r_values
        ]
        lines.append(f"| {k} | " + " | ".join(row) + " |")
    lines += [
        "",
        f"log-log slope of seconds vs terms (terms >= 10): {prob['loglog_slope_seconds_vs_terms']:.3f}; "
        f"median {1e6 * prob['median_seconds_per_term']:.1f} us per term.",
    ]

    over = summary["scaling_overlap"]
    lines += [
        "",
        "## E4b Lemma 1 cost",
        "",
        f"- Peak r of Lemma 1 wall-clock per n (m = 2n, k = 2): {over['lemma1_peak_r_by_n']}.",
        f"- log-log slope of seconds vs C(n, r)^2 (terms >= 100): {over['lemma1_loglog_slope_seconds_vs_terms']:.3f}.",
        f"- Relative spread of Lemma 1 median time over k = 1..6 at fixed (m, n, r): "
        f"{100 * over['lemma1_relative_spread_over_k']:.1f}%.",
        f"- Max |Lemma 1 - Eq. 34| on points where both were timed: {over['max_lemma1_vs_eq34_abs_diff']:.2e}; "
        f"Eq. 34 untimed (over term cap): {over['eq34_untimed_points']} points.",
        "",
        "| k | Lemma 1 terms | Lemma 1 ms (median) | Eq. 34 terms | Eq. 34 ms (median) |",
        "|---:|---:|---:|---:|---:|",
    ]
    for cell in over["adaptive_cells"]:
        lines.append(
            f"| {cell['k']} | {cell['lemma1_terms']} | {1e3 * cell['lemma1_seconds']['median']:.2f} | "
            f"{cell['eq34_terms']} | {1e3 * cell['eq34_seconds']['median']:.2f} |"
        )

    outcomes = summary["adaptive_outcomes"]
    lines += [
        "",
        "## E5 adaptive outcomes (mean +- std over seeds)",
        "",
        "| m | n | k | C(n+k, n) | Eq. 16 matches | max Pr_adap | participation ratio | mean r/n |",
        "|---:|---:|---:|---:|---|---:|---:|---:|",
    ]
    for cell in outcomes["cells"]:
        lines.append(
            f"| {cell['m']} | {cell['n']} | {cell['k']} | {cell['outcome_count_eq16']} | "
            f"{cell['eq16_matches_all_seeds']} | "
            f"{cell['max_outcome_probability']['mean']:.3f} +- {cell['max_outcome_probability']['std']:.3f} | "
            f"{cell['participation_ratio']['mean']:.2f} +- {cell['participation_ratio']['std']:.2f} | "
            f"{cell['mean_detected_fraction']['mean']:.3f} +- {cell['mean_detected_fraction']['std']:.3f} |"
        )

    alg = summary["algorithm1"]
    lines += ["", "## E6 Algorithm 1", ""]
    for form, values in alg["forms"].items():
        ratio = values["expectation_over_overlap"]
        lines += [
            f"- **{form}** ({values['records']} records): max |expectation - closed form| = "
            f"{values['max_abs_expectation_minus_closed_form']:.2e}; expectation / normalised overlap = "
            f"{ratio['mean']:.3f} +- {ratio['std']:.3f} (IQR {ratio['q25']:.3f}-{ratio['q75']:.3f}, "
            f"n = {ratio['n']}); log-log slope of error vs T = {values['loglog_slope_error_vs_T']:.3f}.",
            "  - mean abs error vs own expectation by T: "
            + ", ".join(
                f"T={t}: {v:.2e}"
                for t, v in values["mean_abs_error_vs_expectation_by_T"].items()
            ),
            "  - mean abs error vs normalised overlap (Eq. 39) by T: "
            + ", ".join(
                f"T={t}: {v:.2e}"
                for t, v in values["mean_abs_error_vs_normalised_overlap_by_T"].items()
            ),
        ]
    lines.append(
        f"- single-device form skipped for {alg['single_device_skipped_no_distinct_pair']} k = 1 instances "
        "(no distinct same-r outcome pair exists)."
    )

    gurvits = summary["gurvits"]
    lines += [
        "",
        "## E7 Gurvits estimator",
        "",
        "| matrix | n | mean abs Per | ||A||^n | error at max N | max sqrt(N) err / ||A||^n | slope err vs N |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for cell in gurvits["cells"]:
        last = list(cell["mean_abs_error_by_samples"].values())[-1]
        lines.append(
            f"| {cell['kind']} | {cell['size']} | {cell['mean_abs_permanent']:.2e} | {cell['mean_norm_bound']:.2e} | "
            f"{last:.2e} | {cell['max_scaled_error']:.3f} | {cell['loglog_slope_error_vs_samples']:.3f} |"
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--identities", type=Path, required=True)
    parser.add_argument("--scaling-probability", type=Path, required=True)
    parser.add_argument("--scaling-overlap", type=Path, required=True)
    parser.add_argument("--adaptive-outcomes", type=Path, required=True)
    parser.add_argument("--algorithm1", type=Path, required=True)
    parser.add_argument("--gurvits", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    summary = {
        "identities": summarize_identities(load_completed(args.identities)),
        "scaling_probability": summarize_scaling_probability(
            load_completed(args.scaling_probability)
        ),
        "scaling_overlap": summarize_scaling_overlap(
            load_completed(args.scaling_overlap)
        ),
        "adaptive_outcomes": summarize_adaptive_outcomes(
            load_completed(args.adaptive_outcomes)
        ),
        "algorithm1": summarize_algorithm1(load_completed(args.algorithm1)),
        "gurvits": summarize_gurvits(load_completed(args.gurvits)),
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "phase03_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    (args.out / "phase03_summary.md").write_text(_markdown(summary), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
