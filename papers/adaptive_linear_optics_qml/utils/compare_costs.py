"""Phase 05 fair comparison: quantum versus classical cost (claims CC1-CC3).

Usage (from the paper folder):

    python utils/compare_costs.py \
        --scaling-probability outdir/phase03/scaling_probability/run_... \
        --scaling-overlap outdir/phase03/scaling_overlap/run_... \
        --adaptive-outcomes outdir/phase03/adaptive_outcomes/run_... \
        --algorithm1 outdir/phase03/algorithm1_shots/run_... \
        --merlin outdir/phase04/merlin_crosscheck/run_... \
        --results results

Applies the comparison protocol frozen before any table was generated:

- the Hoeffding shot model T(eps, delta) = ceil(ln(2/delta) / (2 eps^2));
- Algorithm 1 runs T / Pr_U[p] (as printed) and T / (Pr_U[p] Pr_V[q]^2)
  (corrected for the normalised kernel);
- classical permanent-term counts;
- the regime rule: polynomial if the local log-log exponent between m = 64
  and 128 exceeds the one between m = 16 and 32 by at most 1.0.

No new experiment runs. Writes ``phase05_comparison.{json,md}`` and
``phase05_cost_comparison.png`` to ``--results`` (and the figure also to the
E4b run directory).
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from plot_style import SERIES_COLORS, SERIES_MARKERS, apply_style, save, scope_footer
from summarize_results import load_completed

EPSILONS = (0.01, 0.05)
DELTA = 0.05
REGIME_MODES = (16, 32, 64, 128)
EXPONENT_JUMP_LIMIT = 1.0

COMMENSURABILITY = [
    {
        "comparison": "Quantum device cost (shots / runs) vs paper's classical algorithms (permanent terms)",
        "status": "PARTIALLY_COMMENSURABLE",
        "reason": "Same quantity and the same additive eps and delta, but different cost units (a device run vs a "
        "permanent term). Only scaling in m is compared, not absolute cost.",
    },
    {
        "comparison": "Quantum device wall-clock vs classical wall-clock",
        "status": "EVIDENCE_MISSING",
        "reason": "No hardware execution. Simulated shots carry no physical time.",
    },
    {
        "comparison": "Lemma 1 vs Eq. 34 (vs brute-force state vector)",
        "status": "COMMENSURABLE",
        "reason": "Same instances, same quantity, same permanent routine and hardware (E4b).",
    },
    {
        "comparison": "MerLin adaptation vs classical algorithms (advantage axis)",
        "status": "INCOMPARABLE",
        "reason": "MerLin FeedForwardBlock is itself a classical simulator of the device, not the quantum device. "
        "Phase 4 compared it with the oracle for correctness (COMMENSURABLE there, max difference 1.8e-15).",
    },
    {
        "comparison": "Paper-reported values",
        "status": "N/A",
        "reason": "The paper reports no numerical results. Its claims are asymptotic.",
    },
]


def hoeffding_shots(epsilon: float, delta: float) -> int:
    """Shots for additive eps with failure probability delta (Hoeffding)."""
    return math.ceil(math.log(2.0 / delta) / (2.0 * epsilon**2))


def classify(counts_by_m: dict[int, float]) -> tuple[str, float, float]:
    """Apply the frozen polynomial / super-polynomial rule to counts at REGIME_MODES."""
    m0, m1, m2, m3 = REGIME_MODES
    low = math.log(counts_by_m[m1] / counts_by_m[m0]) / math.log(m1 / m0)
    high = math.log(counts_by_m[m3] / counts_by_m[m2]) / math.log(m3 / m2)
    label = "polynomial" if high - low <= EXPONENT_JUMP_LIMIT else "super-polynomial"
    return label, low, high


def regime_map(adaptive_outcomes: dict) -> list[dict]:
    """Regime map over (n scale, k scale) from the E5 analytic table."""
    grouped: dict[tuple[str, str], dict[int, dict]] = defaultdict(dict)
    for row in adaptive_outcomes["analytic"]:
        grouped[(row["n_scale"], row["k_scale"])][row["m"]] = row
    missing = [
        m for m in REGIME_MODES if any(m not in rows for rows in grouped.values())
    ]
    if missing:
        raise ValueError(f"E5 analytic table lacks m = {missing}")
    rows = []
    for (n_scale, k_scale), by_m in sorted(grouped.items()):
        entry = {"n_scale": n_scale, "k_scale": k_scale}
        for key in (
            "probability_worst_terms",
            "lemma1_worst_terms",
            "quantum_outcomes_eq16",
        ):
            label, low, high = classify({m: float(by_m[m][key]) for m in REGIME_MODES})
            entry[key] = {
                "counts": {str(m): by_m[m][key] for m in REGIME_MODES},
                "class": label,
                "exponent_16_32": low,
                "exponent_64_128": high,
            }
        entry["classical_probability_efficient"] = (
            entry["probability_worst_terms"]["class"] == "polynomial"
        )
        entry["classical_overlap_efficient"] = (
            entry["lemma1_worst_terms"]["class"] == "polynomial"
        )
        entry["quantum_overlap_efficient"] = (
            entry["quantum_outcomes_eq16"]["class"] == "polynomial"
        )
        entry["probability_window"] = not entry["classical_probability_efficient"]
        entry["overlap_window"] = (
            entry["quantum_overlap_efficient"]
            and not entry["classical_overlap_efficient"]
        )
        rows.append(entry)
    return rows


def paper_expectations(rows: list[dict]) -> dict:
    """Compare the regime map with the paper's stated regimes (Sec. 3.2, 4.1, 4.2, Conclusion).

    Paper statements (worst case r = n), as (n scale, k scale) sets:
    - classical probability efficient iff k = O(1), or n = O(1), or both are O(log m) (Table 2);
    - classical overlap efficient iff n is O(1) or O(log m) (Tables 3-4);
    - quantum overlap efficient iff C(n+k, n) = poly(m): n = O(1), or k = O(1), or both O(log m) (Eq. 16);
    - overlap advantage window: n = O(m) and k = O(1) only (Conclusion).
    """
    small = {"O(1)"}
    log = {"O(log m)"}
    agreement = {}
    for row in rows:
        n_scale, k_scale = row["n_scale"], row["k_scale"]
        expected = {
            "classical_probability_efficient": k_scale in small
            or n_scale in small
            or (n_scale in log and k_scale in log),
            "classical_overlap_efficient": n_scale in small | log,
            "quantum_overlap_efficient": n_scale in small
            or k_scale in small
            or (n_scale in log and k_scale in log),
            "overlap_window": n_scale == "O(m)" and k_scale in small,
        }
        agreement[f"n={n_scale}, k={k_scale}"] = {
            key: {"observed": row[key], "paper": value, "agrees": row[key] == value}
            for key, value in expected.items()
        }
    agreement_count = sum(
        cell["agrees"] for entry in agreement.values() for cell in entry.values()
    )
    total = sum(len(entry) for entry in agreement.values())
    return {"cells": agreement, "agreeing": agreement_count, "total": total}


def instance_costs(algorithm1: dict, scaling_overlap: dict) -> list[dict]:
    """Per-instance quantum runs (E6 two-device records) vs classical Lemma 1 / Eq. 34 terms."""
    rows: dict[tuple[int, int, int], list[dict]] = defaultdict(list)
    for record in algorithm1["records"]:
        if record["form"] != "two_device":
            continue
        m, n, k = record["m"], record["n"], record["k"]
        r = sum(record["outcome_p"])
        entry = {
            "r": r,
            "prob_p": record["prob_p"],
            "prob_q": record["prob_q"],
            "lemma1_terms": math.comb(n, r) ** 2,
            "eq34_terms": math.comb(m - k + n - r - 1, n - r),
            "brute_force_dimension": math.comb(m + n - 1, n),
        }
        for epsilon in EPSILONS:
            shots = hoeffding_shots(epsilon, DELTA)
            entry[f"runs_printed_eps{epsilon}"] = shots / record["prob_p"]
            entry[f"runs_corrected_eps{epsilon}"] = shots / (
                record["prob_p"] * record["prob_q"] ** 2
            )
        rows[(m, n, k)].append(entry)
    lemma1_seconds = [
        r["lemma1_seconds"]
        for r in scaling_overlap["records"]
        if r["lemma1_seconds"] is not None and r["n"] <= 4
    ]
    table = []
    for (m, n, k), entries in sorted(rows.items()):
        summary = {"m": m, "n": n, "k": k, "instances": len(entries)}
        for key in entries[0]:
            values = np.array([e[key] for e in entries], dtype=float)
            summary[key] = {
                "median": float(np.median(values)),
                "q25": float(np.quantile(values, 0.25)),
                "q75": float(np.quantile(values, 0.75)),
            }
        table.append(summary)
    return table, float(np.median(lemma1_seconds))


def lemma1_vs_eq34(scaling_overlap: dict) -> dict:
    """CC3: term counts and measured times of Lemma 1, Eq. 34 and brute force on E4b points."""
    photon: dict[tuple[int, int], list[dict]] = defaultdict(list)
    adaptive: dict[int, list[dict]] = defaultdict(list)
    for record in scaling_overlap["records"]:
        (photon if record["sweep"] == "photon_sweep" else adaptive)[
            (record["n"], record["r"])
            if record["sweep"] == "photon_sweep"
            else record["k"]
        ].append(record)

    def stats(group: list[dict], key: str) -> float | None:
        values = [g[key] for g in group if g[key] is not None]
        return float(np.median(values)) if len(values) == len(group) else None

    half_r = []
    for (n, r), group in sorted(photon.items()):
        if r != n // 2:
            continue
        m = group[0]["m"]
        half_r.append(
            {
                "m": m,
                "n": n,
                "k": group[0]["k"],
                "r": r,
                "lemma1_terms": group[0]["lemma1_terms"],
                "eq34_terms": group[0]["eq34_terms"],
                "brute_force_dimension": math.comb(m + n - 1, n),
                "lemma1_seconds_median": stats(group, "lemma1_seconds"),
                "eq34_seconds_median": stats(group, "eq34_seconds"),
            }
        )
    by_k = [
        {
            "k": k,
            "lemma1_terms": group[0]["lemma1_terms"],
            "eq34_terms": group[0]["eq34_terms"],
            "lemma1_seconds_median": stats(group, "lemma1_seconds"),
            "eq34_seconds_median": stats(group, "eq34_seconds"),
        }
        for k, group in sorted(adaptive.items())
    ]
    timed = [
        row
        for row in half_r
        if row["lemma1_seconds_median"] is not None
        and row["eq34_seconds_median"] is not None
    ]
    always_slower_from = None
    for index, row in enumerate(timed):
        if all(
            later["eq34_seconds_median"] > later["lemma1_seconds_median"]
            for later in timed[index:]
        ):
            always_slower_from = row["n"]
            break
    return {
        "half_r_photon_sweep": half_r,
        "adaptive_sweep": by_k,
        "n_where_eq34_has_fewer_terms": [
            row["n"] for row in half_r if row["eq34_terms"] < row["lemma1_terms"]
        ],
        "first_n_from_which_eq34_always_slower": always_slower_from,
    }


M_SWEEP_POINTS = ((8, 4, 2), (12, 6, 2))
M_SWEEP_MODES = (16, 32, 64, 128, 256)


def lemma1_vs_eq34_m_sweep() -> list[dict]:
    """CC3 amendment: analytic term counts at fixed (n, r, k) as m grows."""
    rows = []
    for n, r, k in M_SWEEP_POINTS:
        lemma1 = math.comb(n, r) ** 2
        counts = {str(m): math.comb(m - k + n - r - 1, n - r) for m in M_SWEEP_MODES}
        crossover = next(
            (
                m
                for m in range(n + k, 4097)
                if math.comb(m - k + n - r - 1, n - r) > lemma1
            ),
            None,
        )
        rows.append(
            {
                "n": n,
                "r": r,
                "k": k,
                "lemma1_terms": lemma1,
                "eq34_terms_by_m": counts,
                "first_m_where_eq34_has_more_terms": crossover,
            }
        )
    return rows


def wall_clock(
    scaling_probability: dict, scaling_overlap: dict, merlin: dict
) -> list[dict]:
    rows = []
    prob = [r["seconds"] for r in scaling_probability["records"] if r["timed"]]
    rows.append(
        {
            "workload": "Eq. 28 probability, m=16, n=8, k 1-8, r 0-8 (E4a)",
            "median_seconds": float(np.median(prob)),
            "max_seconds": float(np.max(prob)),
            "total_run_seconds": scaling_probability["elapsed_seconds"],
        }
    )
    lemma = [
        r["lemma1_seconds"]
        for r in scaling_overlap["records"]
        if r["lemma1_seconds"] is not None
    ]
    eq34 = [
        r["eq34_seconds"]
        for r in scaling_overlap["records"]
        if r["eq34_seconds"] is not None
    ]
    rows.append(
        {
            "workload": "Lemma 1 inner product, n 2-12 (E4b)",
            "median_seconds": float(np.median(lemma)),
            "max_seconds": float(np.max(lemma)),
            "total_run_seconds": scaling_overlap["elapsed_seconds"],
        }
    )
    rows.append(
        {
            "workload": "Eq. 34 inner product, timed points <= 1e6 terms (E4b)",
            "median_seconds": float(np.median(eq34)),
            "max_seconds": float(np.max(eq34)),
            "total_run_seconds": None,
        }
    )
    rows.append(
        {
            "workload": "MerLin FeedForwardBlock, 3 blocks per instance, m 4-8 (Phase 4)",
            "median_seconds": float(
                np.median([r["merlin_seconds"] for r in merlin["records"]])
            ),
            "max_seconds": float(
                np.max([r["merlin_seconds"] for r in merlin["records"]])
            ),
            "total_run_seconds": merlin["elapsed_seconds"],
        }
    )
    rows.append(
        {
            "workload": "Brute-force oracle, branches of U and V, m 4-8 (Phase 4)",
            "median_seconds": float(
                np.median([r["oracle_seconds"] for r in merlin["records"]])
            ),
            "max_seconds": float(
                np.max([r["oracle_seconds"] for r in merlin["records"]])
            ),
            "total_run_seconds": None,
        }
    )
    rows.append(
        {
            "workload": "Quantum device (Algorithm 1 / probability shots)",
            "median_seconds": None,
            "max_seconds": None,
            "total_run_seconds": None,
        }
    )
    return rows


def _fmt(value) -> str:
    if value is None:
        return "N/A"
    if isinstance(value, (int, np.integer)) or (
        isinstance(value, float) and value.is_integer() and value < 1e6
    ):
        return f"{int(value):,}"
    return f"{value:.3g}"


def markdown(summary: dict) -> str:
    lines = [
        "# Phase 05 cost comparison (generated by utils/compare_costs.py)",
        "",
        "Result scope: analytic cost counts plus measured classical wall-clock on seeded Haar instances "
        "(V4, synthetic). No hardware. No quantum-advantage claim is made.",
        "",
        f"Hoeffding shots T(eps, delta = {DELTA}): "
        + ", ".join(f"eps = {e}: {_fmt(hoeffding_shots(e, DELTA))}" for e in EPSILONS)
        + ".",
        "",
        "## Commensurability",
        "",
        "| Comparison | Status | Reason |",
        "|---|---|---|",
    ]
    lines += [
        f"| {row['comparison']} | {row['status']} | {row['reason']} |"
        for row in COMMENSURABILITY
    ]

    lines += [
        "",
        "## Regime map (analytic counts at m = 16, 32, 64, 128; worst case r = n, r = n/2 for Lemma 1)",
        "",
        "| n scale | k scale | Eq. 28 terms class | Lemma 1 terms class | C(n+k, n) class | probability window | overlap window |",
        "|---|---|---|---|---|---|---|",
    ]
    for row in summary["regime_map"]:
        lines.append(
            f"| {row['n_scale']} | {row['k_scale']} | {row['probability_worst_terms']['class']} | "
            f"{row['lemma1_worst_terms']['class']} | {row['quantum_outcomes_eq16']['class']} | "
            f"{row['probability_window']} | {row['overlap_window']} |"
        )
    agreement = summary["paper_agreement"]
    lines += [
        "",
        f"Agreement with the paper's stated regimes: {agreement['agreeing']} / {agreement['total']} cells.",
    ]
    disagreements = [
        f"{cell_key}: {key} observed {cell['observed']} vs paper {cell['paper']}"
        for cell_key, entry in agreement["cells"].items()
        for key, cell in entry.items()
        if not cell["agrees"]
    ]
    lines += [f"- Disagreement: {item}" for item in disagreements] or [
        "- No disagreements."
    ]

    lines += [
        "",
        "## Instance-level costs at simulable sizes (E6 two-device records; median [IQR] over 5 seeds)",
        "",
        "E6 picked the most probable same-r pair per instance, which is r = 0 (no photon in the adaptive "
        "modes) for every Haar instance here. So the classical side is the trivial case. Characterisation only.",
        "",
        "| m | n | k | r | Lemma 1 terms | Eq. 34 terms | Pr_U[p] | Pr_V[q] | Alg. 1 runs, printed, eps=0.01 | Alg. 1 runs, corrected, eps=0.01 |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary["instance_costs"]:
        lines.append(
            f"| {row['m']} | {row['n']} | {row['k']} | {_fmt(row['r']['median'])} | "
            f"{_fmt(row['lemma1_terms']['median'])} | {_fmt(row['eq34_terms']['median'])} | "
            f"{row['prob_p']['median']:.3f} [{row['prob_p']['q25']:.3f}-{row['prob_p']['q75']:.3f}] | "
            f"{row['prob_q']['median']:.3f} [{row['prob_q']['q25']:.3f}-{row['prob_q']['q75']:.3f}] | "
            f"{_fmt(row['runs_printed_eps0.01']['median'])} | {_fmt(row['runs_corrected_eps0.01']['median'])} |"
        )
    lines += [
        "",
        f"Median measured Lemma 1 time for n <= 4 (E4b): {summary['lemma1_seconds_small_n'] * 1e3:.3f} ms per inner product.",
        "",
        "## CC3: Lemma 1 vs Eq. 34 vs brute force (E4b photon sweep, m = 2n, k = 2, r = n/2)",
        "",
        "| n | m | Lemma 1 terms | Eq. 34 terms | brute-force dim | Lemma 1 ms | Eq. 34 ms |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary["lemma1_vs_eq34"]["half_r_photon_sweep"]:
        lines.append(
            f"| {row['n']} | {row['m']} | {_fmt(row['lemma1_terms'])} | {_fmt(row['eq34_terms'])} | "
            f"{_fmt(row['brute_force_dimension'])} | "
            f"{_fmt(None if row['lemma1_seconds_median'] is None else row['lemma1_seconds_median'] * 1e3)} | "
            f"{_fmt(None if row['eq34_seconds_median'] is None else row['eq34_seconds_median'] * 1e3)} |"
        )
    lines += [
        "",
        f"At m = 2n, Eq. 34 has fewer terms than Lemma 1 for n in {summary['lemma1_vs_eq34']['n_where_eq34_has_fewer_terms']}, "
        f"but Eq. 34 is slower (median time) for every n >= {summary['lemma1_vs_eq34']['first_n_from_which_eq34_always_slower']}. "
        "Each Eq. 34 term needs two n x n permanents; each Lemma 1 term needs smaller r x r and (n-r) x (n-r) ones.",
        "",
        "### CC3 amendment: analytic terms at fixed (n, r, k) as m grows",
        "",
        "| n | r | k | Lemma 1 terms (any m) | "
        + " | ".join(f"Eq. 34 terms, m={m}" for m in M_SWEEP_MODES)
        + " | first m with Eq. 34 > Lemma 1 |",
        "|---:|---:|---:|---:|" + "---:|" * len(M_SWEEP_MODES) + "---:|",
    ]
    lines += [
        f"| {row['n']} | {row['r']} | {row['k']} | {_fmt(row['lemma1_terms'])} | "
        + " | ".join(_fmt(row["eq34_terms_by_m"][str(m)]) for m in M_SWEEP_MODES)
        + f" | {row['first_m_where_eq34_has_more_terms']} |"
        for row in summary["lemma1_vs_eq34_m_sweep"]
    ]
    lines += [
        "",
        "## Wall-clock (Apple M3, CPU, one process; medians over instances)",
        "",
        "| Workload | median s | max s | total run s |",
        "|---|---:|---:|---:|",
    ]
    lines += [
        f"| {row['workload']} | {_fmt(row['median_seconds'])} | {_fmt(row['max_seconds'])} | {_fmt(row['total_run_seconds'])} |"
        for row in summary["wall_clock"]
    ]
    return "\n".join(lines) + "\n"


def plot(summary: dict, run_dirs: list[Path], results: Path) -> None:
    apply_style()
    figure, axes = plt.subplots(1, 3, figsize=(17, 4.4))

    ax = axes[0]
    rows = summary["lemma1_vs_eq34"]["half_r_photon_sweep"]
    n_values = [row["n"] for row in rows]
    for index, (key, label) in enumerate(
        (
            ("lemma1_terms", "Lemma 1: C(n, r)^2"),
            ("eq34_terms", "Eq. 34: |Phi_{m-k, n-r}|"),
            ("brute_force_dimension", "brute force: C(m+n-1, n)"),
        )
    ):
        ax.plot(
            n_values,
            [row[key] for row in rows],
            color=SERIES_COLORS[index],
            marker=SERIES_MARKERS[index],
            linestyle=("-", "--", ":")[index],
            label=label,
        )
    ax.set_yscale("log")
    ax.set_xlabel("n input photons (m = 2n, k = 2, r = n/2)")
    ax.set_ylabel("terms (analytic count)")
    ax.set_title("(a) CC3 at m = 2n: inner-product terms")
    ax.legend(loc="upper left", fontsize=8)

    ax = axes[1]
    modes_sweep = np.array(M_SWEEP_MODES, dtype=float)
    for index, row in enumerate(summary["lemma1_vs_eq34_m_sweep"]):
        label = f"(n, r, k) = ({row['n']}, {row['r']}, {row['k']})"
        ax.plot(
            modes_sweep,
            [row["eq34_terms_by_m"][str(int(m))] for m in modes_sweep],
            color=SERIES_COLORS[index],
            marker=SERIES_MARKERS[index],
            linestyle="--",
            label=f"Eq. 34, {label}",
        )
        ax.plot(
            modes_sweep,
            [row["lemma1_terms"]] * len(modes_sweep),
            color=SERIES_COLORS[index],
            linestyle="-",
            label=f"Lemma 1, {label}",
        )
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("m modes (n, r, k fixed)")
    ax.set_ylabel("terms (analytic count)")
    ax.set_title("(b) CC3 amendment: terms as m grows")
    ax.legend(loc="upper left", fontsize=7.5)

    ax = axes[2]
    modes = np.array(REGIME_MODES, dtype=float)
    regime = {(row["n_scale"], row["k_scale"]): row for row in summary["regime_map"]}
    series = (
        (
            ("O(m)", "O(1)"),
            "quantum_outcomes_eq16",
            "quantum: C(n+k, n), n = m/2, k = 1",
        ),
        (
            ("O(m)", "O(log m)"),
            "quantum_outcomes_eq16",
            "quantum: C(n+k, n), n = m/2, k = log2 m",
        ),
        (
            ("O(m)", "O(1)"),
            "lemma1_worst_terms",
            "classical Lemma 1: C(n, n/2)^2, n = m/2",
        ),
        (
            ("O(log m)", "O(1)"),
            "lemma1_worst_terms",
            "classical Lemma 1: C(n, n/2)^2, n = log2 m",
        ),
    )
    for index, (cell, key, label) in enumerate(series):
        counts = [float(regime[cell][key]["counts"][str(int(m))]) for m in modes]
        ax.plot(
            modes,
            counts,
            color=SERIES_COLORS[index],
            marker=SERIES_MARKERS[index],
            linestyle="-" if key == "quantum_outcomes_eq16" else "--",
            label=label,
        )
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("m modes")
    ax.set_ylabel("count (analytic)")
    ax.set_title("(c) CC2: quantum outcomes vs classical terms")
    ax.legend(loc="upper left", fontsize=7.5)

    scope_footer(
        figure,
        "analytic counts (no shots, no hardware); window = quantum polynomial, classical super-polynomial",
    )
    figure.tight_layout()
    save(figure, run_dirs, results, "phase05_cost_comparison")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scaling-probability", type=Path, required=True)
    parser.add_argument("--scaling-overlap", type=Path, required=True)
    parser.add_argument("--adaptive-outcomes", type=Path, required=True)
    parser.add_argument("--algorithm1", type=Path, required=True)
    parser.add_argument("--merlin", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    args = parser.parse_args(argv)

    scaling_probability = load_completed(args.scaling_probability)
    scaling_overlap = load_completed(args.scaling_overlap)
    adaptive_outcomes = load_completed(args.adaptive_outcomes)
    algorithm1 = load_completed(args.algorithm1)
    merlin = load_completed(args.merlin)

    rows = regime_map(adaptive_outcomes)
    instances, lemma1_small = instance_costs(algorithm1, scaling_overlap)
    summary = {
        "inputs": {
            "scaling_probability": str(args.scaling_probability),
            "scaling_overlap": str(args.scaling_overlap),
            "adaptive_outcomes": str(args.adaptive_outcomes),
            "algorithm1": str(args.algorithm1),
            "merlin": str(args.merlin),
        },
        "hoeffding": {
            "delta": DELTA,
            "shots": {str(e): hoeffding_shots(e, DELTA) for e in EPSILONS},
        },
        "commensurability": COMMENSURABILITY,
        "regime_map": rows,
        "paper_agreement": paper_expectations(rows),
        "instance_costs": instances,
        "lemma1_seconds_small_n": lemma1_small,
        "lemma1_vs_eq34": lemma1_vs_eq34(scaling_overlap),
        "lemma1_vs_eq34_m_sweep": lemma1_vs_eq34_m_sweep(),
        "wall_clock": wall_clock(scaling_probability, scaling_overlap, merlin),
    }
    args.results.mkdir(parents=True, exist_ok=True)
    (args.results / "phase05_comparison.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    (args.results / "phase05_comparison.md").write_text(
        markdown(summary), encoding="utf-8"
    )
    plot(summary, [args.scaling_overlap], args.results)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
