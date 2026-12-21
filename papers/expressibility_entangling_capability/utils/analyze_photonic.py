"""Evaluate the Phase 04 photonic hypotheses (H1-H6) and draw the photonic figures.

Usage (from the paper folder)::

    python utils/analyze_photonic.py --p1 outdir/<p1 run> [--p2 outdir/<p2 run>]

Writes ``results/photonic_hypotheses.json`` and the figures
``photonic_expressibility.png``, ``photonic_mode_entanglement.png`` (and
``photonic_sample_size.png`` with ``--p2``) to ``results/`` and to each run's
``figures/`` folder.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lib import photonic_analysis as pa  # noqa: E402
from lib.plotting import RESULTS_DIR  # noqa: E402


def _fmt(pair) -> str:
    mean, std = pair
    return f"{mean:.4g} ± {std:.2g}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--p1", type=Path, required=True, help="p1_photonic_descriptors_merlin run"
    )
    parser.add_argument("--p2", type=Path, help="p2_photonic_sample_size_merlin run")
    args = parser.parse_args()

    p1 = pa.load_photonic_metrics(args.p1)
    p2 = pa.load_photonic_metrics(args.p2) if args.p2 else None
    result = {"p1_run": str(args.p1), "p2_run": str(args.p2) if args.p2 else None}
    result |= pa.evaluate_hypotheses(p1, p2)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    output = RESULTS_DIR / "photonic_hypotheses.json"
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")

    pa.save_figure(
        pa.plot_metric_by_depth(p1, "expressibility"),
        args.p1,
        "photonic_expressibility",
    )
    pa.save_figure(
        pa.plot_metric_by_depth(p1, "mode_entangling_capability"),
        args.p1,
        "photonic_mode_entanglement",
    )
    if p2 is not None:
        pa.save_figure(pa.plot_sample_size(p2), args.p2, "photonic_sample_size")

    depths = result["depths"]
    print("### Expr on the Fock state (mean ± std over seeds)\n")
    print(
        "| Geometry | N_F | Template | "
        + " | ".join(f"L={d}" for d in depths)
        + " | Haar U(m) | Fock Haar |"
    )
    print("|---" * (len(depths) + 5) + "|")
    for geometry, data in result["H1_saturation"].items():
        for template, rows in data["templates"].items():
            cells = [
                _fmt(rows["expr_by_depth"][d])
                + ("*" if rows["reaches_lo_haar"][d] else "")
                for d in depths
            ]
            print(
                f"| {geometry} | {data['fock_dimension']} | {template} | "
                + " | ".join(cells)
                + f" | {_fmt(data['lo_haar_expr'])} | {_fmt(data['fock_haar_expr'])} |"
            )
    print("\n(* = within 2 std of Haar U(m))\n\n### Q_mode\n")
    print(
        "| Geometry | Template | "
        + " | ".join(f"L={d}" for d in depths)
        + " | phase | Haar U(m) | Fock Haar |"
    )
    print("|---" * (len(depths) + 5) + "|")
    for geometry, data in result["H2_entanglement"].items():
        for template, rows in data["templates"].items():
            cells = [_fmt(rows["q_by_depth"][d]) for d in depths]
            phase = "-" if data["phase_q"] is None else _fmt(data["phase_q"])
            print(
                f"| {geometry} | {template} | "
                + " | ".join(cells)
                + f" | {phase} | {_fmt(data['lo_haar_q'])} | {_fmt(data['fock_haar_q'])} |"
            )
    print("\nH1 verdicts:", json.dumps(result["H1_verdict"], indent=1))
    print(
        "H3 columns to reach Haar U(m) Expr:",
        json.dumps(result["H3_columns_to_reach_lo_haar_expr"]),
    )
    print("H5:", json.dumps(result["H5_one_body_purity"]))
    if "ranking_m8_n3_vs_n4" in result:
        print("Ranking:", json.dumps(result["ranking_m8_n3_vs_n4"]))
    if "H6_sample_size" in result:
        for name, data in result["H6_sample_size"].items():
            print(name, [(r["n_pairs"], round(r["expr"][0], 5)) for r in data["rows"]])
    print(f"\nwrote {output}")


if __name__ == "__main__":
    main()
