"""Compare reproduced descriptors with the paper's tables and figure orderings.

Usage (from the paper folder)::

    python utils/compare_with_paper.py --fig1 outdir/run_A --table2 outdir/run_B \
        --table3 outdir/run_C --widths outdir/run_D

Every option is optional; each given run adds its section. The full result is
written to ``results/comparison.json`` and printed as Markdown tables.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lib import analysis  # noqa: E402
from lib import paper_values as paper  # noqa: E402
from lib.plotting import RESULTS_DIR  # noqa: E402


def _row(name: str, cell: dict) -> str:
    flag = "yes" if cell["within_tolerance"] else "**no**"
    std = cell["ours_std"] or 0.0
    return f"| {name} | {cell['ours_mean']:.4f} ± {std:.4f} | {cell['paper']} | {cell['difference']:+.4f} | {flag} |"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--fig1", type=Path, help="E1 run (single qubit)")
    parser.add_argument("--table2", type=Path, help="E2/E3/E4 run (n = 4, L = 1..5)")
    parser.add_argument("--table3", type=Path, help="E5 run (Fig. 5 configurations)")
    parser.add_argument("--widths", type=Path, help="E8 run (n = 6, 8)")
    args = parser.parse_args()

    result: dict = {}
    header = "| Item | Ours (mean ± std) | Paper | Difference | Within 2 std + rounding |\n|---|---|---|---|---|"
    if args.fig1:
        result["fig1"] = {
            "run": str(args.fig1),
            **analysis.fig1_comparison(analysis.load_summary(args.fig1)),
        }
        for n_pairs, rows in result["fig1"].items():
            if n_pairs == "run":
                continue
            print(f"\n### Fig. 1 D_KL ({n_pairs} pairs)\n{header}")
            for circuit, cell in rows.items():
                print(_row(circuit, cell))
    if args.table2:
        summary = analysis.load_summary(args.table2)
        table = analysis.table_ii_comparison(summary)
        orders = {
            "fig3_expressibility": analysis.ordering_comparison(
                summary, 4, paper.FIG3_ORDER_L1, "expressibility"
            ),
            "fig4_entangling_capability": analysis.ordering_comparison(
                summary, 4, paper.FIG4_ORDER_L1, "entangling_capability"
            ),
        }
        result["table2"] = {"run": str(args.table2), **table, "orderings": orders}
        for metric in ("expressibility", "entangling_capability"):
            print(f"\n### Table II {metric}\n{header}")
            for circuit, cells in table["rows"].items():
                print(_row(circuit, cells[metric]))
        print(
            "\n### CRZ vs CRX pairs (C4)\n| CRZ/CRX | CRX more expressible (gap/noise) | CRX more entangling (gap/noise) |\n|---|---|---|"
        )
        for pair in table["crz_crx_pairs"]:
            print(
                f"| {pair['crz']}/{pair['crx']} | {pair['crx_more_expressible']} ({pair['expr_gap_over_noise']:.1f}) "
                f"| {pair['crx_more_entangling']} ({pair['ent_gap_over_noise']:.1f}) |"
            )
        for name, order in orders.items():
            print(
                f"\n{name}: Spearman rho = {order['spearman_rho']:.3f} (p = {order['spearman_p']:.1e})"
            )
    if args.table3:
        rows = analysis.table_iii_comparison(analysis.load_summary(args.table3))
        result["table3"] = {"run": str(args.table3), "rows": rows}
        for metric in ("expressibility", "entangling_capability"):
            print(f"\n### Table III {metric}\n{header}")
            for configuration, cells in rows.items():
                print(_row(configuration, cells[metric]))
    if args.widths:
        summary = analysis.load_summary(args.widths)
        orders = {}
        for n_qubits in (6, 8):
            orders[f"n{n_qubits}_expressibility"] = analysis.ordering_comparison(
                summary, n_qubits, paper.FIG7_EXPR_ORDER[n_qubits], "expressibility"
            )
            orders[f"n{n_qubits}_entangling_capability"] = analysis.ordering_comparison(
                summary,
                n_qubits,
                paper.FIG7_ENT_ORDER[n_qubits],
                "entangling_capability",
            )
        result["fig7"] = {"run": str(args.widths), "orderings": orders}
        print()
        for name, order in orders.items():
            print(
                f"Fig. 7 {name}: Spearman rho = {order['spearman_rho']:.3f} (p = {order['spearman_p']:.1e})"
            )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    output = RESULTS_DIR / "comparison.json"
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"\nwrote {output}")


if __name__ == "__main__":
    main()
