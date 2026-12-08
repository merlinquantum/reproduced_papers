"""Apply the predeclared claim rules to the row- and column-layout QSNN runs.

Reads sweep summaries (``outdir/sweeps/<id>/summary.json``) and writes
``results/column_layout_verdicts.{json,md}``. The rules are those of LOG.md,
"Column-layout verdict check - plan" (Phase 1 / Phase 5 rules, unchanged).
Classical runs do not use the encoder and are shared by both layouts.

Usage: python utils/compare_column_layout.py --sweeps-dir outdir/sweeps --out results
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))
sys.path.insert(0, str(PROJECT_DIR.parents[1]))

from lib.analysis import paired_comparison  # noqa: E402

TIE_MARGIN = 0.03
COLUMN = {"model.encoder_layout": "column"}


def load_rows(sweeps_dir: Path, sweep_id: str) -> list[dict]:
    """Rows of one complete sweep summary.

    Raises
    ------
    ValueError
        If the sweep is not complete.
    """
    summary = json.loads((sweeps_dir / sweep_id / "summary.json").read_text())
    if summary["verdict"] != "COMPLETE SWEEP":
        raise ValueError(f"{sweep_id} is {summary['verdict']}")
    return summary["rows"]


def per_seed(sweeps_dir: Path, sweep_id: str, config: str, **candidate) -> dict:
    """Per-seed metric of the unique candidate matching ``config`` and ``candidate`` exactly.

    Raises
    ------
    ValueError
        If zero or several candidates match.
    """
    matches = [
        row
        for row in load_rows(sweeps_dir, sweep_id)
        if Path(row["candidate"]["config"]).stem == config
        and {k: v for k, v in row["candidate"].items() if k != "config"} == candidate
    ]
    if len(matches) != 1:
        raise ValueError(f"{sweep_id} {config} {candidate}: {len(matches)} matches")
    return dict(zip(matches[0]["seeds"], matches[0]["metric_values"]))


def classify(comparison: dict) -> str:
    """Outcome class of a paired difference (tie rule of the Phase 1 plan)."""
    low, high = comparison["ci95_low"], comparison["ci95_high"]
    if low <= 0 <= high and abs(comparison["mean_difference"]) < TIE_MARGIN:
        return "tie"
    if low > 0:
        return "positive"
    if high < 0:
        return "negative"
    return "inconclusive"


def summarise(comparison: dict) -> dict:
    """Paired comparison plus its outcome class."""
    return {**comparison, "class": classify(comparison)}


def margin(values: dict, slim: str, base: str) -> dict:
    """Per-seed robustness margin: (slim drop) - (base drop), drop = acc(-20) - acc(-40)."""
    return {
        seed: (values[(slim, -20.0)][seed] - values[(slim, -40.0)][seed])
        - (values[(base, -20.0)][seed] - values[(base, -40.0)][seed])
        for seed in values[(slim, -40.0)]
    }


def layout_evidence(sweeps_dir: Path, layout: str) -> dict:
    """Collect every per-seed vector the rules need, for one encoder layout."""
    is_column = layout == "column"
    extra = COLUMN if is_column else {}

    def e1(method: str, noise: float) -> dict:
        stem = f"e1_{method}_original"
        if not is_column:
            return per_seed(
                sweeps_dir, "e1_main", stem, **{"channel.noise_power_db": noise}
            )
        if method != "slimqfl_pole" and noise == -40.0:
            sweep = "e1_column_layout"
        else:
            sweep = "col_e1_channel"
        return per_seed(
            sweeps_dir, sweep, stem, **{"channel.noise_power_db": noise}, **extra
        )

    lr001 = {
        (m, n): e1(m, n) for m in ("slimqfl", "vanilla_qfl") for n in (-40.0, -20.0)
    }
    lr001.update(
        {("slimqfl_pole", n): e1("slimqfl_pole", n) for n in (-40.0, -30.0, -20.0)}
    )
    lr001[("slimqfl", -30.0)] = e1("slimqfl", -30.0)
    lr001[("vanilla_qfl", -30.0)] = e1("vanilla_qfl", -30.0)

    per_group_u8 = {
        "channel.noise_power_db": -20.0,
        "federated.aggregation": "per_group",
    }
    severe = {"channel.u_whole": 9.0, "channel.noise_power_db": -20.0}
    if is_column:
        cells_sweeps = ("col_e1_channel", "col_s2_severe")
    else:
        cells_sweeps = ("s1_sensitivity", "s2_severe_outage")
    cells = {
        "u8 Algorithm 2": (lr001[("slimqfl", -20.0)], lr001[("vanilla_qfl", -20.0)]),
        "u8 per-group": (
            per_seed(
                sweeps_dir,
                cells_sweeps[0],
                "e1_slimqfl_original",
                **per_group_u8,
                **extra,
            ),
            lr001[("vanilla_qfl", -20.0)],
        ),
    }
    vanilla_u9 = per_seed(
        sweeps_dir, cells_sweeps[1], "e1_vanilla_qfl_original", **severe, **extra
    )
    cells["u9 Algorithm 2"] = (
        per_seed(sweeps_dir, cells_sweeps[1], "e1_slimqfl_original", **severe, **extra),
        vanilla_u9,
    )
    cells["u9 per-group"] = (
        per_seed(
            sweeps_dir,
            cells_sweeps[1],
            "e1_slimqfl_original",
            **severe,
            **{"federated.aggregation": "per_group"},
            **extra,
        ),
        vanilla_u9,
    )

    tuned_lr = {
        "slimqfl": 0.03,
        "slimqfl_pole": 0.03,
        "vanilla_qfl": 0.1 if is_column else 0.03,
    }
    tuned = {}
    for method in ("slimqfl", "vanilla_qfl", "slimqfl_pole"):
        for noise in (-40.0, -20.0):
            candidate = {
                "channel.noise_power_db": noise,
                "training.lr": tuned_lr[method],
            }
            sweep = "col_p5_tuned" if is_column else "p5_tuned_e1"
            tuned[(method, noise)] = per_seed(
                sweeps_dir, sweep, f"e1_{method}_original", **candidate, **extra
            )

    a1_sweep = "col_a1_ideal" if is_column else "a1_ideal"
    a1 = {
        m: per_seed(sweeps_dir, a1_sweep, f"a1_{m}_original", **extra)
        for m in ("slimqfl", "vanilla_qfl", "vanilla_qfl_2l", "slimqfl_joint")
    }
    return {
        "lr001": lr001,
        "cells": cells,
        "tuned": tuned,
        "tuned_lr": tuned_lr,
        "a1": a1,
    }


def classical_evidence(sweeps_dir: Path) -> dict:
    """Encoder-independent classical runs (stored row-era sweeps)."""
    stems = {
        "classical_fl": "e1_classical_fl_classical",
        "classical_slimfl": "e1_classical_slimfl_classical",
        "logistic_fl": "e1_logistic_fl_classical",
    }
    lr001 = {
        (m, n): per_seed(sweeps_dir, "e1_main", stem, **{"channel.noise_power_db": n})
        for m, stem in stems.items()
        for n in (-40.0, -20.0)
    }
    tuned = {
        (m, n): per_seed(
            sweeps_dir,
            "p5_tuned_e1",
            stem,
            **{"channel.noise_power_db": n, "training.lr": 0.3},
        )
        for m, stem in stems.items()
        for n in (-40.0, -20.0)
    }
    return {"lr001": lr001, "tuned": tuned}


def apply_rules(quantum: dict, classical: dict) -> dict:
    """Predeclared rules for one layout; returns comparisons and claim outcomes."""
    lr001 = quantum["lr001"]
    gaps = {
        n: summarise(
            paired_comparison(lr001[("slimqfl", n)], lr001[("vanilla_qfl", n)])
        )
        for n in (-40.0, -30.0, -20.0)
    }
    primary_supported = (
        gaps[-20.0]["positive_seeds"] >= 4
        and gaps[-20.0]["t_pvalue"] < 0.05
        and gaps[-20.0]["mean_difference"] > 0
        and gaps[-40.0]["class"] == "tie"
    )
    cells = {
        name: summarise(paired_comparison(slim, vanilla))
        for name, (slim, vanilla) in quantum["cells"].items()
    }
    cell_classes = {cell["class"] for cell in cells.values()}
    if primary_supported:
        c1 = "supported"
    elif cell_classes <= {"tie", "negative"}:
        c1 = "unsupported"
    elif "positive" in cell_classes:
        c1 = "unresolved"
    else:
        c1 = "unsupported"
    c2 = "supported" if primary_supported else "unsupported"

    mechanism = {}
    for label, q_values, c_values in (
        ("lr 0.01", lr001, classical["lr001"]),
        ("tuned", quantum["tuned"], classical["tuned"]),
    ):
        quantum_margin = margin(q_values, "slimqfl", "vanilla_qfl")
        classical_margin = margin(c_values, "classical_slimfl", "classical_fl")
        mechanism[label] = {
            "quantum_margin": summarise(
                paired_comparison(quantum_margin, dict.fromkeys(quantum_margin, 0.0))
            ),
            "quantum_minus_classical": summarise(
                paired_comparison(quantum_margin, classical_margin)
            ),
        }

    c3 = {}
    for noise in (-40.0, -20.0):
        for quantum_method in ("slimqfl", "vanilla_qfl"):
            for classical_method in ("classical_fl", "logistic_fl"):
                key = f"{quantum_method} - {classical_method} @ {int(noise)} dB"
                c3[key] = summarise(
                    paired_comparison(
                        quantum["tuned"][(quantum_method, noise)],
                        classical["tuned"][(classical_method, noise)],
                    )
                )
    c3_outcome = (
        "supported"
        if all(v["class"] == "positive" for v in c3.values())
        else "unsupported"
        if any(v["class"] == "negative" for v in c3.values())
        else "inconclusive"
    )

    pole = {}
    for noise in (-40.0, -30.0, -20.0):
        values = np.array(list(lr001[("slimqfl_pole", noise)].values()))
        pole[str(noise)] = {
            "mean": float(values.mean()),
            "std": float(values.std(ddof=1)),
        }
    pole_vs_slim = summarise(
        paired_comparison(lr001[("slimqfl", -40.0)], lr001[("slimqfl_pole", -40.0)])
    )
    c4 = (
        "supported"
        if all(v["mean"] > 0.25 for v in pole.values())
        and pole_vs_slim["class"] == "positive"
        else "unsupported"
    )

    a1 = quantum["a1"]
    c5 = {
        other: summarise(paired_comparison(a1["slimqfl"], a1[other]))
        for other in ("vanilla_qfl", "vanilla_qfl_2l", "slimqfl_joint")
    }
    c5_outcome = (
        "supported" if c5["vanilla_qfl"]["class"] == "positive" else "unsupported"
    )

    means = {
        f"{m} @ {int(n)} dB (lr 0.01)": float(np.mean(list(lr001[(m, n)].values())))
        for (m, n) in lr001
    }
    means.update(
        {
            f"{m} @ {int(n)} dB (tuned)": float(
                np.mean(list(quantum["tuned"][(m, n)].values()))
            )
            for (m, n) in quantum["tuned"]
        }
    )
    return {
        "means": means,
        "tuned_lr": quantum["tuned_lr"],
        "slimqfl_minus_vanilla_lr001": {str(n): g for n, g in gaps.items()},
        "threshold_aggregation_cells": cells,
        "mechanism": mechanism,
        "c3_tuned": c3,
        "pole": pole,
        "slimqfl_minus_pole_at_-40": pole_vs_slim,
        "c5_ideal": c5,
        "outcomes": {"C1": c1, "C2": c2, "C3": c3_outcome, "C4": c4, "C5": c5_outcome},
    }


def pp(comparison: dict) -> str:
    """Format a paired comparison in percentage points."""
    return (
        f"{100 * comparison['mean_difference']:+.1f} "
        f"[{100 * comparison['ci95_low']:+.1f}, {100 * comparison['ci95_high']:+.1f}] "
        f"{comparison['positive_seeds']}/5, {comparison['class']}"
    )


def to_markdown(result: dict) -> str:
    """Side-by-side markdown table of both layouts."""
    row, col = result["row"], result["column"]
    lines = [
        "# Claim rules under the row and column encoder layouts",
        "",
        "Generated by `utils/compare_column_layout.py` from sweep summaries. Rules: LOG.md,"
        ' "Column-layout verdict check - plan". Paired differences in pp, 95 % t-interval,'
        " seeds > 0 out of 5, outcome class (tie = CI contains 0 and |gap| < 3 pp).",
        "Classical runs are encoder-independent and shared.",
        "",
        "| Comparison | Row layout | Column layout |",
        "|---|---|---|",
    ]
    for n in ("-40.0", "-30.0", "-20.0"):
        lines.append(
            f"| SlimQFL - Vanilla QFL, lr 0.01, {n[:-2]} dB "
            f"| {pp(row['slimqfl_minus_vanilla_lr001'][n])} "
            f"| {pp(col['slimqfl_minus_vanilla_lr001'][n])} |"
        )
    for name in row["threshold_aggregation_cells"]:
        lines.append(
            f"| SlimQFL - Vanilla QFL, -20 dB, {name} "
            f"| {pp(row['threshold_aggregation_cells'][name])} "
            f"| {pp(col['threshold_aggregation_cells'][name])} |"
        )
    for label in ("lr 0.01", "tuned"):
        for key, text in (
            ("quantum_margin", "quantum robustness margin"),
            ("quantum_minus_classical", "quantum - classical margin"),
        ):
            lines.append(
                f"| {text} ({label}) | {pp(row['mechanism'][label][key])} "
                f"| {pp(col['mechanism'][label][key])} |"
            )
    for key in row["c3_tuned"]:
        lines.append(
            f"| tuned {key} | {pp(row['c3_tuned'][key])} | {pp(col['c3_tuned'][key])} |"
        )
    lines.append(
        f"| SlimQFL - SlimQFL-Pole, -40 dB | {pp(row['slimqfl_minus_pole_at_-40'])} "
        f"| {pp(col['slimqfl_minus_pole_at_-40'])} |"
    )
    for other in row["c5_ideal"]:
        lines.append(
            f"| ideal: SlimQFL - {other} | {pp(row['c5_ideal'][other])} "
            f"| {pp(col['c5_ideal'][other])} |"
        )
    lines += [
        "",
        "| Claim | Row layout | Column layout | Changed |",
        "|---|---|---|---|",
    ]
    for claim in row["outcomes"]:
        a, b = row["outcomes"][claim], col["outcomes"][claim]
        lines.append(f"| {claim} | {a} | {b} | {'yes' if a != b else 'no'} |")
    lines += [
        "",
        f"Tuned lr (validation-selected): row {row['tuned_lr']}, column {col['tuned_lr']}.",
        "",
        "| Mean test accuracy (%) | Row layout | Column layout |",
        "|---|---:|---:|",
    ]
    for key in col["means"]:
        lines.append(
            f"| {key} | {100 * row['means'][key]:.1f} | {100 * col['means'][key]:.1f} |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sweeps-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    classical = classical_evidence(args.sweeps_dir)
    result = {
        layout: apply_rules(layout_evidence(args.sweeps_dir, layout), classical)
        for layout in ("row", "column")
    }
    result["changed_claims"] = [
        claim
        for claim in result["row"]["outcomes"]
        if result["row"]["outcomes"][claim] != result["column"]["outcomes"][claim]
    ]
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "column_layout_verdicts.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    markdown = to_markdown(result)
    (args.out / "column_layout_verdicts.md").write_text(markdown)
    print(markdown)


if __name__ == "__main__":
    main()
