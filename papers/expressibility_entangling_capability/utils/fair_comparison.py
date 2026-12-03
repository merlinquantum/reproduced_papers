"""Phase 05: run the frozen fair-comparison protocol on completed runs.

Usage (from the paper folder)::

    python utils/fair_comparison.py --e2 outdir/<E2 run> --e5 outdir/<E5 run> \
        --e8 outdir/<E8 run> --e10 outdir/<E10 run> --p1 outdir/<p1 run>

Writes ``results/fair_comparison.json`` and ``results/fair_comparison.png`` and
prints the Markdown tables. Deterministic: C12 Jacobians use seeds 0-4.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lib import analysis  # noqa: E402
from lib import fair_comparison as fc  # noqa: E402
from lib import paper_values as paper  # noqa: E402
from lib.plotting import (  # noqa: E402
    REFERENCE_COLOR,
    RESULTS_DIR,
    SERIES_COLORS,
    TEXT_COLOR,
    _style_axes,
    plt,
)

HARDWARE = {
    "local": "local CPU (WSL, Python 3.12.3)",
    "remote": "reproduced-papers-2, NVIDIA L4",
}


def _plot(e10_metrics: dict, front: list[dict], c12: dict, haar_floor: float):
    figure, (left, right) = plt.subplots(
        1, 2, figsize=(11, 4.0), gridspec_kw={"width_ratios": [1, 1.3]}
    )
    configurations = fc._gate_configurations(e10_metrics)
    left.scatter(
        [e["n_two_qubit_gates"] for e in configurations],
        [e["expressibility_mean"] for e in configurations],
        s=12,
        color="#c8c8c8",
        label="all templates, L = 1..10",
    )
    costs = sorted({e["n_two_qubit_gates"] for e in configurations})
    envelope = [
        min(
            e["expressibility_mean"]
            for e in configurations
            if e["n_two_qubit_gates"] <= c
        )
        for c in costs
    ]
    left.step(
        costs,
        envelope,
        where="post",
        color=SERIES_COLORS[0],
        lw=2,
        label="best mean at <= cost",
    )
    left.scatter(
        [e["n_two_qubit_gates"] for e in front],
        [e["expressibility_mean"] for e in front],
        s=18,
        color=SERIES_COLORS[0],
        edgecolors="white",
        lw=0.6,
        zorder=3,
        label="Pareto front (2-std ties kept)",
    )
    # Label only the informative low-cost part of the front (above 2x the floor).
    for entry in [
        e
        for e in front
        if e["expressibility_mean"] > 2 * haar_floor and e["n_two_qubit_gates"] > 0
    ]:
        left.annotate(
            f"{entry['circuit']}·L{entry['layers']}",
            (entry["n_two_qubit_gates"], entry["expressibility_mean"]),
            textcoords="offset points",
            xytext=(4, 4),
            fontsize=7,
            color=TEXT_COLOR,
        )
    left.axhline(
        haar_floor,
        color=REFERENCE_COLOR,
        ls="--",
        lw=1,
        label="Haar floor (5000 pairs)",
    )
    left.set_yscale("log")
    left.set_xlabel("Two-qubit gates", fontsize=8, color=TEXT_COLOR)
    left.set_ylabel("Expr, D_KL (log scale)", fontsize=8, color=TEXT_COLOR)
    left.set_title(
        "Expressibility at matched two-qubit cost (E10, n = 4)",
        fontsize=9,
        color=TEXT_COLOR,
    )
    left.legend(frameon=False, fontsize=7)
    _style_axes(left)

    labels = [f"{r['crz']}/{r['crx']}\nL{r['layers']}" for r in c12["rows"]]
    x = np.arange(len(labels))
    width = 0.38
    right.bar(
        x - width / 2 - 0.01,
        [np.mean(r["dim_crz"]) for r in c12["rows"]],
        width,
        color=SERIES_COLORS[1],
        label="CRZ template",
    )
    right.bar(
        x + width / 2 + 0.01,
        [np.mean(r["dim_crx"]) for r in c12["rows"]],
        width,
        color=SERIES_COLORS[0],
        label="CRX twin",
    )
    right.axhline(
        c12["max_dimension"],
        color=REFERENCE_COLOR,
        ls="--",
        lw=1,
        label="max (2N - 2 = 30)",
    )
    right.set_xticks(x, labels, fontsize=6)
    right.set_ylabel("Effective dimension (QGT rank)", fontsize=8, color=TEXT_COLOR)
    right.set_title(
        "C12: reachable-manifold dimension of CRX/CRZ twins (5 random points)",
        fontsize=9,
        color=TEXT_COLOR,
    )
    right.set_ylim(0, 36)
    right.legend(frameon=False, fontsize=7, loc="upper left", ncol=3)
    _style_axes(right)
    figure.suptitle(
        "paper-accurate inputs (5000 pairs, 75 bins, 5 seeds); locally re-analysed, no new runs",
        fontsize=8,
        color=REFERENCE_COLOR,
    )
    figure.tight_layout()
    return figure


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for name, help_text in (
        ("--e2", "E2/E3/E4 run (n = 4, L = 1..5)"),
        ("--e5", "E5 run (Fig. 5 topologies)"),
        ("--e8", "E8 run (n = 6, 8)"),
        ("--e10", "E10 run (n = 4, L = 1..10)"),
        ("--p1", "Phase 04 p1 photonic run"),
    ):
        parser.add_argument(name, type=Path, required=True, help=help_text)
    args = parser.parse_args()
    started = time.perf_counter()

    runs = {}
    specs = {
        "e2": (
            "19 gate templates, n = 4, L = 1..5 (paper method + in-paper twins)",
            "paper-accurate",
            "local",
            "COMMENSURABLE with paper controls (C2, C3, C4, C12)",
        ),
        "e5": (
            "Fig. 5 topologies NN/CB/AA (paper method + in-paper NN control)",
            "paper-accurate",
            "local",
            "COMMENSURABLE (C5)",
        ),
        "e8": (
            "19 gate templates, n = 6, 8",
            "paper-accurate (5 seeds vs paper's 3)",
            "remote",
            "COMMENSURABLE (C8 orderings)",
        ),
        "e10": (
            "19 gate templates, n = 4, L = 1..10 + Haar floor (cost-matched control)",
            "paper-accurate",
            "remote",
            "COMMENSURABLE (C2/C10 cost-matched)",
        ),
        "p1": (
            "MerLin adaptation: interferometer templates (Fock states)",
            "adaptation, simulated (ideal photons)",
            "remote",
            "COMMENSURABLE within photonic (M1); PARTIALLY_COMMENSURABLE with gate results (trends only); absolute values INCOMPARABLE",
        ),
    }
    for key, (role, scope, where, comparison_status) in specs.items():
        path = getattr(args, key)
        status, metrics = fc.load_run(path)
        runs[key.upper()] = {
            "path": str(path),
            "role": role,
            "scope": scope,
            "hardware": HARDWARE[where],
            "status": status,
            "metrics": metrics,
            "comparison_status": comparison_status,
        }

    e10 = runs["E10"]["metrics"]
    configurations = fc._gate_configurations(e10)
    haar = next(
        e for e in e10["summary"] if e["circuit"] == "haar" and e["n_qubits"] == 4
    )
    fronts = {
        key: fc.pareto_front(configurations, key)
        for key in ("n_two_qubit_gates", "n_parameters")
    }
    agreement = {
        key: fc.cost_matched_agreement(configurations, key)
        for key in ("n_two_qubit_gates", "n_parameters")
    }
    twins = fc.twin_comparison(runs["E2"]["metrics"])
    topologies = fc.topology_comparison(runs["E5"]["metrics"])
    e8_summary = {
        (e["circuit"], e["n_qubits"], e["layers"], e["n_pairs"]): e
        for e in runs["E8"]["metrics"]["summary"]
    }
    orderings = {
        f"n{n}_{metric}": analysis.ordering_comparison(e8_summary, n, order[n], metric)
        for n in (6, 8)
        for metric, order in (
            ("expressibility", paper.FIG7_EXPR_ORDER),
            ("entangling_capability", paper.FIG7_ENT_ORDER),
        )
    }
    c12 = fc.c12_effective_dimensions(runs["E2"]["metrics"])
    m1 = fc.photonic_connectivity(runs["P1"]["metrics"])
    systems = fc.systems_table(runs)

    commit = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True
    ).stdout.strip()
    result = {
        "protocol": "LOG.md, Phase 5 Comparison Plan (frozen 2026-12-03T14:19:32+01:00)",
        "code_commit": commit,
        "working_tree": "dirty (paper folder uncommitted)",
        "command": "python utils/fair_comparison.py "
        + " ".join(
            f"--{k} {getattr(args, k)}" for k in ("e2", "e5", "e8", "e10", "p1")
        ),
        "tie_rule": "|delta mean| <= 2 sqrt(std_a^2 + std_b^2)",
        "systems": systems,
        "classical_ml_baseline": "N/A: no learning task; claims compare circuit templates against Haar references (Phase 1 plan)",
        "c2_c10_cost_matched": {
            "haar_floor": [haar["expressibility_mean"], haar["expressibility_std"]],
            "pareto_fronts": {
                key: [
                    {
                        "circuit": e["circuit"],
                        "layers": e["layers"],
                        key: e[key],
                        "expr": e["expressibility_mean"],
                        "std": e["expressibility_std"],
                    }
                    for e in front
                ]
                for key, front in fronts.items()
            },
            "agreement_with_l1_ordering": agreement,
        },
        "c4_twins": twins,
        "c5_topologies": topologies,
        "c5_paper_reported": {
            k: {"expr": v[0], "ent": v[1]} for k, v in paper.TABLE_III.items()
        },
        "c8_orderings": orderings,
        "c12_effective_dimension": c12,
        "m1_photonic_connectivity": m1,
        "photonic_vs_gate": "PARTIALLY_COMMENSURABLE: trend-level only (saturation, ranking transfer, connectivity); absolute Expr/Ent INCOMPARABLE (different state spaces and Haar references)",
    }
    result["analysis_seconds"] = time.perf_counter() - started
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "fair_comparison.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    figure = _plot(e10, fronts["n_two_qubit_gates"], c12, haar["expressibility_mean"])
    figure.savefig(RESULTS_DIR / "fair_comparison.png", dpi=150, bbox_inches="tight")

    print(
        "### Systems\n\n| System | Role | Scope | Records obs/exp | Seeds | Hardware | Wall-clock (s) | Comparison status |\n|---|---|---|---|---|---|---|---|"
    )
    for row in systems:
        print(
            f"| {row['system']} ({row['run']}) | {row['role']} | {row['scope']} | {row['records_observed']}/{row['records_expected']} | {row['seeds']} | {row['hardware']} | {row['wall_clock_seconds']:.0f} | {row['comparison_status']} |"
        )
    print("\n### C2/C10 cost-matched\n")
    for key, data in agreement.items():
        print(
            f"{key}: agree {data['agree']}, disagree {data['disagree']}, matched ties {data['matched_ties']}, L1 ties excluded {data['l1_ties_excluded']}, fraction {data['agreement_fraction']:.3f} -> {data['verdict']}"
        )
    for key, front in fronts.items():
        print(
            f"Pareto front vs {key}: "
            + ", ".join(
                f"{e['circuit']}·L{e['layers']}({e[key]}: {e['expressibility_mean']:.4f})"
                for e in front
            )
        )
    print(
        f"Haar floor: {haar['expressibility_mean']:.4f} ± {haar['expressibility_std']:.4f}"
    )
    print(
        "\n### C4 twins (winner per L = 1..5)\n\n| Pair | Expr winners | Ent winners |\n|---|---|---|"
    )
    for crz, crx in paper.TABLE_II_CRZ_CRX_PAIRS:
        rows = [r for r in twins if r["crz"] == crz]
        print(
            f"| {crz}/{crx} | {' '.join(r['expr_winner'] for r in rows)} | {' '.join(r['ent_winner'] for r in rows)} |"
        )
    print("\n### C5 topologies\n")
    for row in topologies:
        print(
            f"{row['a']} vs {row['b']}: Expr {row['expr_a']:.4f} vs {row['expr_b']:.4f} -> {row['more_expressible']}; Ent {row['ent_a']:.3f} vs {row['ent_b']:.3f} -> {row['more_entangling']}"
        )
    print("\n### C8 orderings\n")
    for name, data in orderings.items():
        print(f"{name}: rho {data['spearman_rho']:.3f}")
    print(
        "\n### C12 effective dimension (mean over 5 points)\n\n| Pair | L | params | CRZ | CRX | Expr gap CRZ-CRX |\n|---|---|---|---|---|---|"
    )
    for r in c12["rows"]:
        print(
            f"| {r['crz']}/{r['crx']} | {r['layers']} | {r['n_parameters']} | {r['dim_crz']} | {r['dim_crx']} | {r['expr_gap_crz_minus_crx']:+.4f} |"
        )
    print(
        f"supported={c12['supported']} crz_never_larger={c12['crz_never_larger']} pearson(deficit, gap)={c12['deficit_vs_expr_gap_pearson']:.3f}"
    )
    print("\n### M1 photonic connectivity (m = 8)\n")
    for r in m1["rows"]:
        print(
            f"n={r['n_photons']} L={r['layers']} MZIs={r['mzi_count']}: butterfly {r['expr_butterfly']:.4f} vs brick {r['expr_brick']:.4f} -> {r['winner']}"
        )
    print(
        f"M1 supported={m1['supported']}; analysis {result['analysis_seconds']:.1f} s"
    )


if __name__ == "__main__":
    main()
